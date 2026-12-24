package com.reeju.foodvision.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.reeju.foodvision.BuildConfig
import com.reeju.foodvision.data.*
import com.reeju.foodvision.health.HealthConnectWriter
import com.reeju.foodvision.nutrition.*
import com.reeju.foodvision.vision.*
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.time.Instant
import java.time.ZoneId
import java.util.UUID

enum class Screen { HOME, REVIEW, SETTINGS }
enum class HealthStatus { CHECKING, UNAVAILABLE, INSTALLABLE, NOT_CONNECTED, CONNECTED }

data class UiState(
    val screen: Screen = Screen.HOME,
    val meals: List<Meal> = emptyList(),
    val draft: Meal? = null,
    val draftIsNew: Boolean = false,
    val analysing: Boolean = false,
    val progress: String? = null,
    val message: String? = null,
    val health: HealthStatus = HealthStatus.CHECKING,
    /** Null until the phone has answered. */
    val phoneAi: Boolean? = null,
)

class AppViewModel(app: Application) : AndroidViewModel(app) {
    private val store = MealStore(app)
    private val health = HealthConnectWriter(app)
    private val gemini = GeminiClient(BuildConfig.GEMINI_BASE_URL)
    private val phone = PhoneAnalyser()
    private val foods = viewModelScope.async(Dispatchers.IO) { FoodDb(app.assets.open("foods.tsv").bufferedReader()) }
    private val photos = File(app.filesDir, "photos").apply { mkdirs() }
    private val syncLock = Mutex()
    private var analysis: Job? = null
    val settings = Settings(app)

    private val _state = MutableStateFlow(UiState())
    val state = _state.asStateFlow()

    init { viewModelScope.launch { reload() } }

    fun open(screen: Screen) = _state.update { it.copy(screen = screen) }
    fun say(text: String?) = _state.update { it.copy(message = text) }

    private suspend fun reload() {
        val meals = withContext(Dispatchers.IO) { store.visible() }
        _state.update { it.copy(meals = meals) }
    }

    // --- Photo to draft

    /** Checked again whenever the app opens: a system update can add the model. */
    fun checkPhoneAi() { viewModelScope.launch { phoneAi() } }

    private suspend fun phoneAi() = phone.supported().also { found -> _state.update { it.copy(phoneAi = found) } }

    /** False when foods have to be added by hand. */
    fun canRecognise() = settings.useCloud || _state.value.phoneAi != false

    /** A meal without a photo, for any phone. */
    fun addByHand() = _state.update {
        it.copy(draft = blank(UUID.randomUUID().toString(), Instant.now(), null), draftIsNew = true, screen = Screen.REVIEW)
    }

    private fun blank(id: String, time: Instant, photo: String?) =
        Meal(id, "", MealKind.at(time.atZone(ZoneId.systemDefault()).toLocalTime()), time, photo, emptyList())

    /** Sends the user to Settings when the cloud is chosen but no key is set. Checked before a photo is chosen, and again for shared photos. */
    fun ready(): Boolean {
        if (!settings.useCloud || settings.apiKey.isNotBlank()) return true
        _state.update { it.copy(screen = Screen.SETTINGS, message = "Add your Gemini API key, or switch to the phone's own AI.") }
        return false
    }

    fun analyse(uri: Uri) {
        if (_state.value.analysing || !ready()) return
        discardDraft()
        runAnalysis {
            val image = withContext(Dispatchers.IO) { ImagePrep.prepare(getApplication(), uri) }
            val id = UUID.randomUUID().toString()
            val time = image.takenAt ?: Instant.now()
            val found = if (settings.useCloud || phoneAi()) detect(image.jpeg, "") else null
            val photo = File(photos, "$id.jpg")
            withContext(Dispatchers.IO) { photo.writeBytes(image.jpeg) }
            val draft = blank(id, time, photo.path)
            if (found != null) show(draft.copy(name = found.first, items = found.second), isNew = true, found.third)
            else _state.update {
                it.copy(
                    draft = draft, draftIsNew = true, screen = Screen.REVIEW,
                    message = "This phone has no built-in food recognition. Tap Add food to enter what you ate.",
                )
            }
        }
    }

    /** Runs the same photo again with extra information from the user. */
    fun reanalyse(note: String) {
        val draft = _state.value.draft ?: return
        val photo = draft.photo ?: return
        runAnalysis {
            val jpeg = withContext(Dispatchers.IO) { File(photo).readBytes() }
            val (dish, items, skipped) = detect(jpeg, note)
            show((_state.value.draft ?: draft).copy(name = dish, items = items), _state.value.draftIsNew, skipped)
        }
    }

    fun cancelAnalysis() { analysis?.cancel() }

    private fun runAnalysis(block: suspend () -> Unit) {
        analysis = viewModelScope.launch {
            _state.update { it.copy(analysing = true, progress = null, message = null) }
            try {
                block()
            } catch (e: VisionException) {
                say(e.message)
            } finally {
                _state.update { it.copy(analysing = false) }
            }
        }
    }

    private suspend fun detect(jpeg: ByteArray, note: String): Triple<String, List<MealItem>, Int> {
        val db = foods.await()
        val found = if (settings.useCloud) gemini.analyse(jpeg, note, settings.apiKey, settings.model)
            else phone.analyse(jpeg, note, db) { text -> _state.update { it.copy(progress = text) } }
        val items = withContext(Dispatchers.Default) {
            found.items.map { d ->
                val match = d.food ?: d.per100g?.let { db.match(d.query, it)?.food }
                MealItem(
                    d.name, d.query, d.grams, d.gramsLow, d.gramsHigh, match?.per100g ?: d.per100g!!,
                    if (match != null) Source.USDA else Source.AI_ESTIMATE, match?.name, match?.fdcId, d.per100g,
                )
            }
        }
        return Triple(found.dish, items, found.skipped)
    }

    private fun show(draft: Meal, isNew: Boolean, skipped: Int) = _state.update {
        it.copy(
            draft = draft, draftIsNew = isNew, screen = Screen.REVIEW,
            message = when {
                skipped > 0 -> "$skipped item(s) had impossible values and were left out. Add them yourself if needed."
                !settings.useCloud && draft.items.any { i -> i.source == Source.AI_ESTIMATE } ->
                    "Some foods are not in the USDA table, so their calories are a rough guess. Choose a similar food to improve them."
                else -> null
            },
        )
    }

    // --- Draft editing

    fun edit(meal: Meal) = _state.update { it.copy(draft = meal, draftIsNew = false, screen = Screen.REVIEW) }
    fun change(f: (Meal) -> Meal) = _state.update { it.copy(draft = it.draft?.let(f)) }
    fun changeItem(index: Int, f: (MealItem) -> MealItem) =
        change { m -> m.copy(items = m.items.mapIndexed { i, item -> if (i == index) f(item) else item }) }

    fun useFood(index: Int?, food: Food) {
        if (index != null) {
            changeItem(index) { it.copy(per100g = food.per100g, source = Source.USDA, matchName = food.name, fdcId = food.fdcId) }
        } else change {
            it.copy(items = it.items + MealItem(food.name, food.name, 100.0, 100.0, 100.0, food.per100g, Source.USDA, food.name, food.fdcId))
        }
    }

    fun useEstimate(index: Int) = changeItem(index) { item ->
        item.estimate?.let { item.copy(per100g = it, source = Source.AI_ESTIMATE, matchName = null, fdcId = null) } ?: item
    }

    suspend fun search(text: String): List<Food> {
        val db = foods.await()
        return withContext(Dispatchers.Default) { db.search(text, 30).map { it.food } }
    }

    fun discardDraft() {
        val s = _state.value
        if (s.draftIsNew) s.draft?.photo?.let { File(it).delete() }
        _state.update { it.copy(draft = null, draftIsNew = false, screen = Screen.HOME) }
    }

    // --- Saving and syncing

    fun save() {
        val s = _state.value
        val draft = s.draft ?: return
        val meal = draft.copy(
            name = draft.name.ifBlank { draft.items.take(3).joinToString(", ") { it.name.substringBefore(',') }.take(80) }, sync = SyncState.PENDING,
            version = if (s.draftIsNew) 1 else draft.version + 1,
        )
        _state.update { it.copy(draft = null, draftIsNew = false, screen = Screen.HOME) }
        viewModelScope.launch {
            withContext(Dispatchers.IO) { store.save(meal) }
            sync()
            val synced = _state.value.meals.any { it.id == meal.id && it.sync == SyncState.SYNCED }
            say(if (synced) "Saved and sent to Health Connect" else "Saved on this phone. It is not in Health Connect yet.")
        }
    }

    fun delete(meal: Meal) {
        _state.update { it.copy(draft = null, draftIsNew = false, screen = Screen.HOME) }
        viewModelScope.launch {
            withContext(Dispatchers.IO) {
                store.save(meal.copy(sync = SyncState.DELETING))
                meal.photo?.let { File(it).delete() }
            }
            sync()
        }
    }

    fun refreshHealth() { viewModelScope.launch { sync() } }

    /** Sends everything still waiting. Safe to repeat: records are keyed by meal id and version. */
    private suspend fun sync() = syncLock.withLock {
        val status = try {
            when {
                health.installable() -> HealthStatus.INSTALLABLE
                !health.available() -> HealthStatus.UNAVAILABLE
                health.ready() -> HealthStatus.CONNECTED
                else -> HealthStatus.NOT_CONNECTED
            }
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            HealthStatus.UNAVAILABLE
        }
        _state.update { it.copy(health = status) }
        if (status == HealthStatus.CONNECTED) withContext(Dispatchers.IO) {
            for (meal in store.unsynced()) try {
                if (meal.sync == SyncState.DELETING) {
                    health.delete(meal.id)
                    store.remove(meal.id)
                } else {
                    health.upsert(meal)
                    store.markSynced(meal.id, meal.version)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                say("Health Connect did not accept \"${meal.name}\": ${e.message ?: e.javaClass.simpleName}")
            }
        }
        reload()
    }
}

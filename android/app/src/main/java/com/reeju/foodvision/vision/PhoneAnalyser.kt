package com.reeju.foodvision.vision

import android.graphics.BitmapFactory
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.ImagePart
import com.google.mlkit.genai.prompt.TextPart
import com.google.mlkit.genai.prompt.generateContentRequest
import com.reeju.foodvision.nutrition.FoodDb
import com.reeju.foodvision.nutrition.Nutrients
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.withTimeoutOrNull

/** Recognises food with the model built into the phone (Gemini Nano). No key, no internet, nothing leaves the phone. */
class PhoneAnalyser {
    private val model by lazy { Generation.getClient() }

    /** False only when the phone says it has no such model, as most phones do. Other trouble is left for [analyse] to report. */
    suspend fun supported(): Boolean = try {
        withTimeoutOrNull(10_000) { model.checkStatus() } != FeatureStatus.UNAVAILABLE
    } catch (e: GenAiException) {
        e.errorCode !in NO_MODEL
    }

    suspend fun analyse(jpeg: ByteArray, note: String, db: FoodDb, onProgress: (String?) -> Unit): Detection = try {
        prepare(onProgress)
        val hint = if (note.isBlank()) "" else "\nThe person eating adds: \"${note.trim().take(200)}\""
        val seen = parse(ask(jpeg, PROMPT + hint))
        // The model names food well but knows little nutrition, so USDA supplies the figures wherever it has the food.
        val items = seen.mapNotNull { item ->
            val food = withContext(Dispatchers.Default) { db.matchByName(item.name, item.query) }?.food
            if (food != null) item.copy(food = food)
            else parseEstimate(ask(jpeg, ESTIMATE + item.name + ", " + item.query))?.let { item.copy(per100g = it) }
        }
        Detection(items.take(3).joinToString(", ") { it.name }.take(80), items, seen.size - items.size)
    } catch (e: TimeoutCancellationException) {
        throw VisionException("The phone's AI took too long. Try again.", e)
    } catch (e: GenAiException) {
        throw VisionException(explain(e), e)
    }

    private suspend fun ask(jpeg: ByteArray, prompt: String): String {
        val bitmap = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)
            ?: throw VisionException("This photo could not be opened.")
        val request = generateContentRequest(ImagePart(bitmap), TextPart(prompt)) {
            temperature = 0.1f
            topK = 10
            maxOutputTokens = 256
        }
        return withTimeout(30_000) { model.generateContent(request) }.candidates.firstOrNull()?.text.orEmpty()
    }

    suspend fun prepare(onProgress: (String?) -> Unit) {
        when (model.checkStatus()) {
            FeatureStatus.AVAILABLE -> return
            FeatureStatus.UNAVAILABLE -> throw VisionException(
                "This phone's built-in AI is not available. Update \"Android AICore\" in the Play Store, or choose Google cloud in Settings.",
            )
        }
        onProgress("Getting the phone's AI model ready. This happens once.")
        model.download().collect { status ->
            when (status) {
                is DownloadStatus.DownloadProgress ->
                    onProgress("Downloading the phone's AI model: ${status.totalBytesDownloaded / 1_000_000} MB")
                is DownloadStatus.DownloadFailed -> throw status.e
                else -> Unit
            }
        }
        onProgress(null)
    }

    private fun explain(e: GenAiException) = when (e.errorCode) {
        GenAiException.ErrorCode.BUSY -> "The phone's AI is busy. Wait a moment and try again."
        GenAiException.ErrorCode.PER_APP_BATTERY_USE_QUOTA_EXCEEDED -> "The phone's AI has reached its battery limit for this app today."
        GenAiException.ErrorCode.BACKGROUND_USE_BLOCKED -> "Keep FoodVision open while it looks at the photo."
        GenAiException.ErrorCode.NOT_ENOUGH_DISK_SPACE -> "There is not enough free storage for the phone's AI model."
        GenAiException.ErrorCode.NEEDS_SYSTEM_UPDATE -> "The phone's AI needs a system update."
        else -> "The phone's AI could not read this photo (error ${e.errorCode}). Try another photo."
    }

    companion object {
        private val NO_MODEL = setOf(
            GenAiException.ErrorCode.NOT_AVAILABLE, GenAiException.ErrorCode.NOT_SUPPORTED,
            GenAiException.ErrorCode.FEATURE_NOT_FOUND, GenAiException.ErrorCode.AICORE_INCOMPATIBLE,
        )

        private const val PROMPT =
            "List every food and drink in this photo, one per line, in exactly this format:\n" +
                "specific name | plain description: main food first, then type and cooking | grams\n" +
                "Example: Chicken curry | chicken curry with sauce | 180\n" +
                "Name the actual dish if you recognise it. Give each separate food its own line, but a burger, pizza, sandwich or " +
                "mixed dish is one line. Typical grams: one egg 50, one banana 120, a sausage 100, a plate of rice or pasta 250, " +
                "a glass 250, a sauce 40. Adjust them to the photo. Write nothing else. If there is no food or drink, write NONE."

        private const val ESTIMATE =
            "Typical nutrition per 100 g of this food as eaten. Answer with one line of four numbers, in exactly this format:\n" +
                "kcal | protein g | carbohydrate g | fat g\nFood: "

        /** A small model judging weight from one photo: assume it can be off by 40% either way. */
        private const val SPREAD = 0.4
        private val ASSEMBLED = listOf("burger", "sandwich", "pizza", "wrap", "taco", "kebab")
        private val NUMBER = Regex("-?\\d+(\\.\\d+)?")

        fun parse(text: String): List<DetectedItem> {
            val rows = text.lines().map { it.trim().trim('|', '*', '-', ' ').split('|').map(String::trim) }
            return withoutParts(rows.mapNotNull(::item).distinctBy { it.name.lowercase() }).ifEmpty {
                throw VisionException(
                    if (text.contains("NONE")) "No food found in this photo."
                    else "The phone's AI gave no usable answer. Try again or use a clearer photo.",
                )
            }
        }

        /** A burger's bun and cheese are already in the burger. Only for foods that are eaten as one piece. */
        private fun withoutParts(items: List<DetectedItem>): List<DetectedItem> {
            val inside = items.filter { i -> ASSEMBLED.any { it in i.name.lowercase() } }.flatMap { FoodDb.tokenize(it.query) }.toSet()
            return items.filter { i -> ASSEMBLED.any { it in i.name.lowercase() } || !inside.containsAll(FoodDb.tokenize(i.name)) }
        }

        private fun item(cells: List<String>): DetectedItem? {
            val grams = NUMBER.find(cells.getOrNull(2) ?: return null)?.value?.toDouble() ?: return null
            if (cells[0].isBlank() || grams !in 1.0..3000.0) return null
            return DetectedItem(
                cells[0].replaceFirstChar(Char::uppercase).take(80), cells[1].ifBlank { cells[0] },
                grams, grams * (1 - SPREAD), grams * (1 + SPREAD), null,
            )
        }

        /** Null unless the four figures are possible and the energy fits the macros. */
        fun parseEstimate(text: String): Nutrients? {
            val n = text.lines().firstOrNull { it.count { c -> c == '|' } >= 3 }?.trim(' ', '|')?.split('|')
                ?.map { NUMBER.find(it)?.value?.toDouble() ?: return null } ?: return null
            if (n.size < 4) return null
            val (kcal, protein, carbs, fat) = n
            val macros = listOf(protein, carbs, fat)
            if (macros.any { it < 0 } || macros.sum() > 100) return null
            val implied = 4 * protein + 4 * carbs + 9 * fat
            return if (kcal in implied * 0.75 - 10..implied * 1.25 + 10 && kcal in 0.0..900.0) Nutrients(kcal, protein, carbs, fat) else null
        }
    }
}

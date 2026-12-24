package com.reeju.foodvision.ui

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.*
import androidx.activity.compose.LocalActivity
import androidx.compose.foundation.clickable
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.core.view.WindowCompat
import androidx.health.connect.client.PermissionController
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil3.compose.AsyncImage
import com.reeju.foodvision.data.Meal
import com.reeju.foodvision.data.SyncState
import com.reeju.foodvision.health.HealthConnectWriter
import com.reeju.foodvision.nutrition.Nutrients
import com.reeju.foodvision.nutrition.total
import java.io.File
import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle
import kotlin.math.roundToInt

const val PRIVACY = "With recognition on this phone, your photo never leaves it. " +
    "With Google cloud, the photo is shrunk, stripped of location, and sent to Google's Gemini API with your own key. " +
    "Google states that content sent on its free tier may be used to improve its products. " +
    "Meals and photos are kept on this phone. When you save a meal, its nutrition is written to Health Connect, " +
    "where health apps you allow, such as Samsung Health, can read it. FoodVision reads nutrition data only to check its own entries."

@Composable
fun App(model: AppViewModel) {
    val state by model.state.collectAsStateWithLifecycle()
    val snackbar = remember { SnackbarHostState() }
    LaunchedEffect(state.message) {
        state.message?.let { snackbar.showSnackbar(it, duration = SnackbarDuration.Long, withDismissAction = true); model.say(null) }
    }
    BackHandler(state.screen != Screen.HOME && !state.analysing) {
        if (state.screen == Screen.REVIEW) model.discardDraft() else model.open(Screen.HOME)
    }
    // The home screen is dark at the bottom, the others are white.
    val window = LocalActivity.current?.window
    LaunchedEffect(window, state.screen) {
        window?.let { WindowCompat.getInsetsController(it, it.decorView).isAppearanceLightNavigationBars = state.screen != Screen.HOME }
    }
    Scaffold(snackbarHost = { SnackbarHost(snackbar) { Snackbar(it, shape = MaterialTheme.shapes.medium, actionColor = Ink, dismissActionContentColor = Ink) } }) { pad ->
        if (state.screen == Screen.HOME) Home(model, state)
        else Box(Modifier.padding(pad).consumeWindowInsets(pad).imePadding().fillMaxSize()) {
            when (state.screen) {
                Screen.HOME -> Unit
                Screen.REVIEW -> state.draft?.let { Review(model, it, state.draftIsNew) }
                Screen.SETTINGS -> SettingsScreen(model, state)
            }
        }
    }
    if (state.analysing) AlertDialog(
        onDismissRequest = {},
        confirmButton = { TextButton(model::cancelAnalysis) { Text("Cancel") } },
        title = { Text("Looking at your food") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                state.progress?.let { Text(it) }
                LinearProgressIndicator(Modifier.fillMaxWidth().height(10.dp).clip(RoundedCornerShape(5.dp)), color = Color(0xFFFF4A33), trackColor = Mint)
            }
        },
    )
}

@Composable
private fun Home(model: AppViewModel, state: UiState) {
    val context = LocalContext.current
    val pick = rememberLauncherForActivityResult(PickVisualMedia()) { it?.let(model::analyse) }
    var cameraFile by rememberSaveable { mutableStateOf<String?>(null) }
    val camera = rememberLauncherForActivityResult(TakePicture()) { ok ->
        if (ok) cameraFile?.let { model.analyse(Uri.parse(it)) }
    }
    val zone = ZoneId.systemDefault()
    val days = state.meals.groupBy { it.time.atZone(zone).toLocalDate() }
    val eaten = days[LocalDate.now()].orEmpty()
    val today = eaten.flatMap { it.items }.total()

    Box(Modifier.fillMaxSize().background(Ink)) {
        LazyColumn(Modifier.fillMaxSize(), contentPadding = WindowInsets.navigationBars.asPaddingValues()) {
            item {
                Column(Modifier.background(Sky).statusBarsPadding()) {
                    Row(Modifier.fillMaxWidth().padding(start = 20.dp, end = 10.dp, top = 12.dp), Arrangement.SpaceBetween, Alignment.Top) {
                        Column(Modifier.weight(1f).padding(top = 4.dp)) {
                            Text(if (today == null) "No meals yet" else "${today.kcal.roundToInt()} kcal today", style = MaterialTheme.typography.displayMedium)
                            Spacer(Modifier.height(6.dp))
                            if (today == null) Text("Add your first meal of the day.", style = MaterialTheme.typography.titleSmall)
                            else Macros(today, Ink)
                        }
                        TextButton({ model.open(Screen.SETTINGS) }) { Text("Settings") }
                    }
                    // The dark sheet overlaps the bottom of the scene with its rounded corners.
                    Box(Modifier.fillMaxWidth()) {
                        Trail(eaten.map { it.kind }.toSet(), Modifier.fillMaxWidth().height(320.dp))
                        Box(Modifier.align(Alignment.BottomCenter).fillMaxWidth().height(26.dp).background(Ink, RoundedCornerShape(topStart = 26.dp, topEnd = 26.dp)))
                    }
                }
            }
            sheetItem {
                Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min), Arrangement.spacedBy(8.dp)) {
                    PrimaryButton("Choose photo", { if (model.ready()) pick.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }, Modifier.weight(1f).fillMaxHeight())
                    SecondaryButton("Take photo", {
                        if (model.ready()) {
                            val file = File(context.cacheDir, "camera").apply { mkdirs() }.resolve("meal.jpg")
                            val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", file)
                            cameraFile = uri.toString()
                            try { camera.launch(uri) } catch (_: ActivityNotFoundException) { model.say("No camera app found on this phone.") }
                        }
                    }, Modifier.weight(1f).fillMaxHeight())
                }
                TextButton(model::addByHand, Modifier.fillMaxWidth(), colors = ButtonDefaults.textButtonColors(contentColor = Mint)) { Text("Add without a photo") }
            }
            if (!model.canRecognise()) sheetItem {
                NoteCard {
                    Text("This phone has no built-in food recognition. Add foods yourself, or let Google cloud recognise them with your own Gemini API key.")
                    SecondaryButton("Recognition settings", { model.open(Screen.SETTINGS) })
                }
            }
            if (state.health != HealthStatus.CONNECTED && state.health != HealthStatus.CHECKING) sheetItem { HealthCard(model, state.health) }
            if (state.meals.isEmpty()) sheetItem { Text("Meals you save will be listed here.", Modifier.padding(horizontal = 8.dp), color = Mint) }
            days.forEach { (day, meals) ->
                if (day != LocalDate.now()) sheetItem(day.toString()) {
                    Text(
                        day.format(DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM)), Modifier.padding(start = 8.dp, top = 10.dp),
                        style = MaterialTheme.typography.titleMedium, color = Color.White,
                    )
                }
                items(meals, key = { it.id }) { Box(sheetPadding) { MealRow(it) { model.edit(it) } } }
            }
            item { Spacer(Modifier.height(8.dp)) }
        }
        // Keeps the clock readable when the list scrolls under it.
        Spacer(Modifier.fillMaxWidth().windowInsetsTopHeight(WindowInsets.statusBars).background(Sky))
    }
}

private val sheetPadding = Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, bottom = 8.dp)

private fun LazyListScope.sheetItem(key: Any? = null, content: @Composable ColumnScope.() -> Unit) =
    item(key) { Column(sheetPadding, content = content) }

@Composable
private fun MealRow(meal: Meal, onClick: () -> Unit) = Row(
    Modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp)).background(Color.White).clickable(onClick = onClick).heightIn(min = 62.dp)
        .padding(horizontal = 12.dp, vertical = 10.dp),
    Arrangement.spacedBy(12.dp), Alignment.CenterVertically,
) {
    meal.photo?.let {
        AsyncImage(File(it), null, Modifier.size(56.dp).clip(RoundedCornerShape(12.dp)), contentScale = ContentScale.Crop)
    }
    Column(Modifier.weight(1f)) {
        Text(meal.name, style = MaterialTheme.typography.titleSmall)
        val time = meal.time.atZone(ZoneId.systemDefault()).format(DateTimeFormatter.ofLocalizedTime(FormatStyle.SHORT))
        val waiting = if (meal.sync == SyncState.PENDING) ", not in Health Connect yet" else ""
        Text("${meal.kind.label}, $time$waiting", style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    Text("${meal.items.total()?.kcal?.roundToInt() ?: 0} kcal", style = MaterialTheme.typography.titleSmall)
}

@Composable
fun Macros(n: Nutrients, color: Color = Soft) = Text(
    "Protein\u00A0${n.protein.roundToInt()}\u00A0g   Carbs\u00A0${n.carbs.roundToInt()}\u00A0g   Fat\u00A0${n.fat.roundToInt()}\u00A0g",
    color = color, style = MaterialTheme.typography.titleSmall,
)

@Composable
private fun HealthCard(model: AppViewModel, status: HealthStatus) {
    val request = rememberLauncherForActivityResult(PermissionController.createRequestPermissionResultContract()) { granted ->
        if (HealthConnectWriter.WRITE !in granted) model.say("Not connected. You can also allow it in Health Connect, under App permissions.")
        model.refreshHealth()
    }
    val context = LocalContext.current
    NoteCard {
        when (status) {
            HealthStatus.UNAVAILABLE -> Text("Health Connect is not available, so meals stay on this phone.")
            HealthStatus.INSTALLABLE -> {
                Text("Install or update Health Connect to share meals with your health app. Until then they stay on this phone.")
                PrimaryButton("Get Health Connect", { if (!openHealthConnectInStore(context)) model.say("Could not open the Play Store.") })
            }
            else -> {
                Text("Connect to Health Connect so health apps such as Samsung Health can pick up your meals.")
                PrimaryButton("Connect", { request.launch(HealthConnectWriter.PERMISSIONS) })
            }
        }
    }
}

private fun openHealthConnectInStore(context: Context): Boolean {
    val page = "details?id=com.google.android.apps.healthdata"
    return listOf("market://$page", "https://play.google.com/store/apps/$page").any {
        try {
            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(it)))
            true
        } catch (_: ActivityNotFoundException) {
            false
        }
    }
}

@Composable
private fun Choice(title: String, detail: String, selected: Boolean, onSelect: () -> Unit) = Row(
    Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(if (selected) Mint else Leaf)
        .selectable(selected, role = Role.RadioButton, onClick = onSelect).padding(12.dp),
    Arrangement.spacedBy(12.dp), Alignment.CenterVertically,
) {
    RadioButton(selected, null)
    Column {
        Text(title, style = MaterialTheme.typography.titleSmall)
        Text(detail, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun SettingsScreen(model: AppViewModel, state: UiState) {
    val context = LocalContext.current
    var cloud by remember { mutableStateOf(model.settings.useCloud) }
    var key by remember { mutableStateOf(model.settings.apiKey) }
    var geminiModel by remember { mutableStateOf(model.settings.model) }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(20.dp), Arrangement.spacedBy(14.dp)) {
        Text("Settings", style = MaterialTheme.typography.headlineMedium)
        Text("Food recognition", style = MaterialTheme.typography.titleMedium)
        Choice("On this phone", if (state.phoneAi == false) "Not available on this phone. You add the foods yourself." else "No key or internet needed. Photos stay on the phone.", !cloud) { cloud = false }
        Choice("Google cloud", "A larger model. Needs a Gemini API key, and photos are sent to Google.", cloud) { cloud = true }
        if (cloud) {
            OutlinedTextField(
                key, { key = it }, Modifier.fillMaxWidth(), label = { Text("Gemini API key") }, singleLine = true,
                visualTransformation = PasswordVisualTransformation(),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                supportingText = { Text("Create one at aistudio.google.com. It is encrypted on this phone.") },
            )
            OutlinedTextField(geminiModel, { geminiModel = it }, Modifier.fillMaxWidth(), label = { Text("Gemini model") }, singleLine = true)
        }
        PrimaryButton("Save settings", {
            model.settings.useCloud = cloud
            model.settings.apiKey = key
            model.settings.model = geminiModel
            model.open(Screen.HOME)
        }, Modifier.fillMaxWidth())
        HorizontalDivider(thickness = 2.dp)
        Text("Health apps", style = MaterialTheme.typography.titleMedium)
        when (state.health) {
            HealthStatus.CONNECTED -> Text("FoodVision is connected to Health Connect.")
            HealthStatus.CHECKING -> Text("Checking Health Connect.")
            else -> HealthCard(model, state.health)
        }
        val samsung = context.packageManager.getLaunchIntentForPackage("com.sec.android.app.shealth")
        if (samsung != null) Text("In Samsung Health, open Settings. Under Health Connect, allow it to read Nutrition. Under Privacy, turn on consent to the processing of health and wellness data. After saving a meal, pull down on the Samsung Health home screen to refresh it. The meal can take a minute or two to appear under Food.")
        else Text("Your meals are available to any app that reads nutrition from Health Connect, once you allow that app there.")
        if (samsung != null) SecondaryButton("Open Samsung Health", { context.startActivity(samsung) })
        HorizontalDivider(thickness = 2.dp)
        Text("Privacy", style = MaterialTheme.typography.titleMedium)
        Text(PRIVACY, style = MaterialTheme.typography.bodyMedium)
        Text("Nutrition data: USDA FoodData Central. Typeface: Overpass, SIL Open Font License.", style = MaterialTheme.typography.bodyMedium)
        TextButton({ model.open(Screen.HOME) }) { Text("Back") }
    }
}

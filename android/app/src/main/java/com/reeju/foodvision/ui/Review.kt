package com.reeju.foodvision.ui

import android.app.DatePickerDialog
import android.app.TimePickerDialog
import android.text.format.DateFormat
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.reeju.foodvision.data.Meal
import com.reeju.foodvision.data.MealKind
import com.reeju.foodvision.nutrition.*
import kotlinx.coroutines.delay
import java.io.File
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle
import kotlin.math.roundToInt

private const val ADD = -1

@Composable
fun Review(model: AppViewModel, meal: Meal, isNew: Boolean) {
    var searching by remember(meal.id) { mutableStateOf<Int?>(null) }
    var note by remember(meal.id) { mutableStateOf("") }
    var confirmDelete by remember { mutableStateOf(false) }
    val total = meal.items.total()
    val valid = meal.items.isNotEmpty() && meal.items.all { it.grams > 0 }

    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(20.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        meal.photo?.let { path ->
            item { AsyncImage(File(path), "Your meal", Modifier.fillMaxWidth().height(200.dp).clip(RoundedCornerShape(20.dp)), contentScale = ContentScale.Crop) }
        }
        item {
            OutlinedTextField(meal.name, { v -> model.change { it.copy(name = v) } }, Modifier.fillMaxWidth(), label = { Text("Meal") }, singleLine = true)
            Spacer(Modifier.height(10.dp))
            Text("${total?.kcal?.roundToInt() ?: 0} kcal", style = MaterialTheme.typography.displaySmall)
            val low = meal.items.sumOf { it.per100g.kcal * minOf(it.gramsLow, it.grams) / 100 }.roundToInt()
            val high = meal.items.sumOf { it.per100g.kcal * maxOf(it.gramsHigh, it.grams) / 100 }.roundToInt()
            if (high > low) Text("Likely between $low and $high, depending on portion size", color = MaterialTheme.colorScheme.onSurfaceVariant)
            total?.let { Macros(it) }
        }
        item {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                MealKind.entries.forEach { k ->
                    FilterChip(meal.kind == k, { model.change { it.copy(kind = k) } }, { Text(k.label, maxLines = 1, style = MaterialTheme.typography.labelMedium) })
                }
            }
            WhenButton(meal.time) { t -> model.change { it.copy(time = t) } }
        }
        itemsIndexed(meal.items) { i, item -> ItemCard(model, meal.id, meal.items.size, i, item) { searching = i } }
        item { TextButton({ searching = ADD }) { Text("Add food") } }
        if (meal.photo != null && model.canRecognise()) item {
            OutlinedTextField(
                note, { note = it }, Modifier.fillMaxWidth(), label = { Text("Tell it more") },
                supportingText = { Text("For example: I ate half, or the sauce is peanut") },
            )
            TextButton({ model.reanalyse(note) }, enabled = note.isNotBlank()) { Text("Analyse again") }
        }
        item {
            Button(model::save, Modifier.fillMaxWidth(), enabled = valid) { Text("Save meal") }
            if (meal.items.isEmpty()) Text("Add at least one food.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            else if (!valid) Text("Every item needs a weight above 0 g.", color = MaterialTheme.colorScheme.error)
            Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween) {
                TextButton(model::discardDraft) { Text(if (isNew) "Discard" else "Cancel") }
                if (!isNew) TextButton({ confirmDelete = true }) { Text("Delete meal", color = MaterialTheme.colorScheme.error) }
            }
        }
    }

    searching?.let { index ->
        FoodSearch(model, meal.items.getOrNull(index)?.query.orEmpty(), { searching = null }) {
            model.useFood(index.takeIf { i -> i != ADD }, it)
            searching = null
        }
    }
    if (confirmDelete) AlertDialog(
        onDismissRequest = { confirmDelete = false },
        title = { Text("Delete this meal?") },
        text = { Text("It is removed from this phone and from Health Connect.") },
        confirmButton = { TextButton({ confirmDelete = false; model.delete(meal) }) { Text("Delete") } },
        dismissButton = { TextButton({ confirmDelete = false }) { Text("Keep") } },
    )
}

@Composable
private fun ItemCard(model: AppViewModel, mealId: String, count: Int, index: Int, item: MealItem, onChange: () -> Unit) {
    // Text is held apart from the number so the field can be empty while typing.
    var grams by remember(mealId, count, index, item.name) { mutableStateOf(item.grams.roundToInt().toString()) }
    OutlinedCard(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(item.name, fontWeight = FontWeight.Medium)
                    Text("${item.nutrients.kcal.roundToInt()} kcal", color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                OutlinedTextField(
                    grams,
                    { text ->
                        grams = text.filter(Char::isDigit).take(4)
                        // A weight typed by the user is no longer uncertain.
                        val typed = grams.toDoubleOrNull() ?: 0.0
                        model.changeItem(index) { it.copy(grams = typed, gramsLow = typed, gramsHigh = typed) }
                    },
                    Modifier.width(110.dp), suffix = { Text("g") }, singleLine = true, isError = item.grams <= 0,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                )
            }
            Text(
                if (item.source == Source.USDA) "USDA: ${item.matchName}" else "AI estimate, no close match in the USDA data",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row {
                TextButton(onChange) { Text("Change food") }
                if (item.source == Source.USDA && item.estimate != null) TextButton({ model.useEstimate(index) }) { Text("Use AI estimate") }
                TextButton({ model.change { m -> m.copy(items = m.items.filterIndexed { i, _ -> i != index }) } }) { Text("Remove") }
            }
        }
    }
}

@Composable
private fun WhenButton(time: Instant, onTime: (Instant) -> Unit) {
    val context = LocalContext.current
    val local = time.atZone(ZoneId.systemDefault())
    TextButton({
        DatePickerDialog(context, { _, y, m, d ->
            TimePickerDialog(context, { _, h, min ->
                val chosen = local.withYear(y).withDayOfMonth(1).withMonth(m + 1).withDayOfMonth(d).withHour(h).withMinute(min)
                onTime(minOf(chosen.toInstant(), Instant.now()))
            }, local.hour, local.minute, DateFormat.is24HourFormat(context)).show()
        }, local.year, local.monthValue - 1, local.dayOfMonth).apply { datePicker.maxDate = System.currentTimeMillis() }.show()
    }) { Text(local.format(DateTimeFormatter.ofLocalizedDateTime(FormatStyle.MEDIUM, FormatStyle.SHORT))) }
}

@Composable
private fun FoodSearch(model: AppViewModel, initial: String, onDismiss: () -> Unit, onPick: (Food) -> Unit) {
    var text by remember { mutableStateOf(initial) }
    var results by remember { mutableStateOf(emptyList<Food>()) }
    LaunchedEffect(text) { delay(200); results = model.search(text) }
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = { TextButton(onDismiss) { Text("Close") } },
        title = { Text("Find a food") },
        text = {
            Column {
                OutlinedTextField(text, { text = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text("English name") })
                LazyColumn(Modifier.heightIn(max = 360.dp)) {
                    items(results, key = { it.fdcId }) { food ->
                        Column(Modifier.fillMaxWidth().clickable { onPick(food) }.padding(vertical = 10.dp)) {
                            Text(food.name)
                            Text("${food.per100g.kcal.roundToInt()} kcal per 100 g", style = MaterialTheme.typography.bodySmall)
                        }
                    }
                }
                if (results.isEmpty() && text.isNotBlank()) Text("Nothing found.")
            }
        },
    )
}

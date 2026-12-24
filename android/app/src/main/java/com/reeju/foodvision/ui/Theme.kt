package com.reeju.foodvision.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.reeju.foodvision.R

// The "Journey map" look shared with the owner's exercise app. Light only, as it is there.
val Ink = Color(0xFF10261D)
val Soft = Color(0xFF41594E)
val Sky = Color(0xFF9ADCF2)
val Mint = Color(0xFFD6E9DC)
val Leaf = Color(0xFFEDF4EF)
val Sun = Color(0xFFFFD84A)
val Note = Color(0xFFFFF3C4)
val Red = Color(0xFFC92F1B)
private val DarkRed = Color(0xFFA82313)

val Overpass = FontFamily(
    Font(R.font.overpass_medium, FontWeight.Medium),
    Font(R.font.overpass_semibold, FontWeight.SemiBold),
    Font(R.font.overpass_bold, FontWeight.Bold),
    Font(R.font.overpass_extrabold, FontWeight.ExtraBold),
    Font(R.font.overpass_black, FontWeight.Black),
)

private fun style(size: Int, weight: FontWeight, line: Double, spacing: Double = 0.0) =
    TextStyle(fontFamily = Overpass, fontSize = size.sp, fontWeight = weight, lineHeight = line.em, letterSpacing = spacing.em)

private val type = Typography(
    displayMedium = style(36, FontWeight.Black, 1.05, -0.02),
    displaySmall = style(34, FontWeight.Black, 1.05, -0.02),
    headlineMedium = style(34, FontWeight.Black, 1.05, -0.02),
    headlineSmall = style(26, FontWeight.Black, 1.15), // dialog titles
    titleLarge = style(20, FontWeight.ExtraBold, 1.2),
    titleMedium = style(20, FontWeight.ExtraBold, 1.2),
    titleSmall = style(17, FontWeight.ExtraBold, 1.25),
    bodyLarge = style(16, FontWeight.Medium, 1.4),
    bodyMedium = style(15, FontWeight.Medium, 1.35),
    bodySmall = style(14, FontWeight.Medium, 1.35),
    labelLarge = style(16, FontWeight.Bold, 1.2),
    labelMedium = style(15, FontWeight.Bold, 1.2),
    labelSmall = style(14, FontWeight.Bold, 1.2),
)

private val colors = lightColorScheme(
    primary = Ink, onPrimary = Color.White, primaryContainer = Mint, onPrimaryContainer = Ink,
    secondary = Soft, onSecondary = Color.White, secondaryContainer = Mint, onSecondaryContainer = Ink,
    tertiary = Red, onTertiary = Color.White, tertiaryContainer = Note, onTertiaryContainer = Ink,
    background = Color.White, onBackground = Ink, surface = Color.White, onSurface = Ink,
    surfaceVariant = Mint, onSurfaceVariant = Soft, surfaceTint = Color.White,
    surfaceContainerLowest = Color.White, surfaceContainerLow = Color.White, surfaceContainer = Leaf,
    surfaceContainerHigh = Color.White, surfaceContainerHighest = Leaf,
    outline = Color(0xFF7D9488), outlineVariant = Mint, error = DarkRed, onError = Color.White,
    inverseSurface = Sun, inverseOnSurface = Ink, inversePrimary = Ink, scrim = Ink,
)

@Composable
fun FoodVisionTheme(content: @Composable () -> Unit) = MaterialTheme(
    colors,
    shapes = Shapes(
        extraSmall = RoundedCornerShape(12.dp), small = RoundedCornerShape(14.dp), medium = RoundedCornerShape(18.dp),
        large = RoundedCornerShape(20.dp), extraLarge = RoundedCornerShape(26.dp),
    ),
    typography = type,
    content = content,
)

// Overpass sits high in its line, so button text is nudged down to look centred.
private val buttonPadding = PaddingValues(start = 14.dp, end = 14.dp, top = 10.dp, bottom = 8.dp)

@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) = Button(
    onClick, modifier.heightIn(min = 50.dp), enabled, RoundedCornerShape(14.dp),
    ButtonDefaults.buttonColors(Red, Color.White, disabledContainerColor = Leaf, disabledContentColor = Soft),
    contentPadding = buttonPadding,
) { Text(text, style = type.titleSmall, textAlign = TextAlign.Center) }

@Composable
fun SecondaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) = Button(
    onClick, modifier.heightIn(min = 50.dp), shape = RoundedCornerShape(14.dp),
    colors = ButtonDefaults.buttonColors(Mint, Ink), contentPadding = buttonPadding,
) { Text(text, style = type.titleSmall, textAlign = TextAlign.Center) }

/** A pale yellow box for something the user may want to act on. */
@Composable
fun NoteCard(content: @Composable ColumnScope.() -> Unit) = Card(
    Modifier.fillMaxWidth(), RoundedCornerShape(18.dp), CardDefaults.cardColors(Note, Ink),
) { Column(Modifier.padding(16.dp), Arrangement.spacedBy(10.dp), content = content) }

@Composable
fun Chip(text: String, selected: Boolean, onClick: () -> Unit) = FilterChip(
    selected, onClick, { Text(text, Modifier.padding(top = 2.dp), maxLines = 1, style = type.labelMedium) },
    Modifier.heightIn(min = 44.dp), shape = RoundedCornerShape(23.dp),
    colors = FilterChipDefaults.filterChipColors(
        containerColor = Mint, labelColor = Ink, selectedContainerColor = Ink, selectedLabelColor = Color.White,
    ),
    border = BorderStroke(0.dp, Color.Transparent),
)

package com.reeju.foodvision.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import com.reeju.foodvision.data.MealKind
import kotlin.math.min

// The scene is drawn in the units of the exercise app's picture: x 0..390, y 122..574, with land running on past both sides.
private const val LEFT = 0f
private const val TOP = 122f
private const val WIDTH = 390f
private const val HEIGHT = 452f

private fun path(d: String) = PathParser().parsePathString(d).toPath()
private class Shape(color: Long, d: String) { val color = Color(color); val path = path(d) }

private val back = listOf(
    Shape(0xFFFFFFFF, "M20 186c4-14 22-16 28-6 8-12 28-8 28 6zM-150 170c4-14 22-16 28-6 8-12 28-8 28 6zM470 190c4-14 22-16 28-6 8-12 28-8 28 6z"),
    Shape(0xFF7FB7D6, "M-600 250L-420 190-300 246-210 196-110 250-40 210 0 262 54 204 92 238 140 186 196 260 262 196 304 238 348 200 390 246 470 200 560 250 660 190 760 240 990 200V420H-600z"),
    Shape(0xFF3F6F9F, "M40 340L188 128 236 186 262 172 390 340z"),
    Shape(0xFF5F92BF, "M40 340L188 128 176 196 206 240 160 290 172 340z"),
    Shape(0xFFFFFFFF, "M188 128L236 186 262 172 290 206 262 200 246 218 226 198 206 222 192 190 172 206 166 182 142 191z"),
    Shape(0xFFD5E9F6, "M188 128L236 186 262 172 290 206 262 200 246 218 226 198 206 222 198 176z"),
    Shape(0xFF4FAE62, "M-600 330C-400 280-200 350 0 330 60 286 120 300 176 250 200 232 236 246 262 280 300 318 340 300 390 316 560 350 760 280 990 320V1200H-600z"),
    Shape(0xFF3F9A56, "M196 243C230 240 246 262 262 280 300 318 340 300 390 316 560 350 760 280 990 320V500C700 470 480 520 390 480 320 452 300 380 240 340 206 316 190 280 196 243z"),
    Shape(0xFF2F86C4, "M-90 462C-60 430 92 440 96 456 100 474 50 484-20 482-60 482-100 476-90 462z"),
    Shape(0xFF7CC1EA, "M8 454h42v3H8zM30 466h40v3H30zM-50 460h36v3h-36z"),
)
private val ground = Shape(0xFF2F8A50, "M-600 560C-300 520-100 570 0 556 80 520 150 560 230 540 300 524 350 540 390 520 560 560 760 520 990 550V1200H-600z")
private val places = listOf(
    Shape(0xFF7A3B2A, "M190 214h34v24h-34z"), Shape(0xFF5C2A1E, "M210 214h14v24h-14z"),
    Shape(0xFFD8412F, "M184 216l22-20 24 20z"), Shape(0xFFFFE9A8, "M196 222h8v8h-8z"),
    Shape(0xFFFFB52E, "M18 516L44 474 74 516z"), Shape(0xFFD98A12, "M44 474L74 516H52z"), Shape(0xFF5A3A12, "M38 516l6-22 8 22z"),
)
private val flag = path("M1-34L24-26 1-18z")
private val legs = path("M-3-16L-6-2M3-16L7-2")
private val pack = path("M-20-38q0-6 6-6h8v26h-8q-6 0-6-6z")
private val coat = path("M-9-40q0-6 6-6h7q6 0 6 6v20q0 5-5 5h-9q-5 0-5-5z")
private val arm = path("M3-38L13-27")
private val stick = path("M14-34L17 0")
private val cap = path("M-9-56q1-10 10-10t10 9l6 2q0 2-3 2H-9z")

private fun pine(x: Int, y: Int, h: Int, near: Boolean): List<Shape> {
    val w = h * 0.42
    fun half(s: Int) = "M$x ${y - h}L${x + s * w * 0.6} ${y - h * 0.55}H${x + s * w * 0.35}L${x + s * w} ${y - h * 0.12}H${x}z"
    return listOf(
        Shape(if (near) 0xFF134E36 else 0xFF1F6B46, half(1)), Shape(if (near) 0xFF1D6A48 else 0xFF2F8A58, half(-1)),
        Shape(0xFF6B4A32, "M${x - h * 0.05} ${y - h * 0.12}h${h * 0.1}v${h * 0.12}h${-h * 0.1}z"),
    )
}

private val farPines = listOf(36 to 352, 56 to 366, 372 to 372, 212 to 398, 232 to 408, 190 to 410, 22 to 420, -40 to 380, -90 to 400, -150 to 372, 440 to 366, 500 to 392, 560 to 370)
    .flatMap { (x, y) -> pine(x, y, 38, false) }
private val nearPines = listOf(Triple(196, 500, 46), Triple(222, 508, 54), Triple(-50, 520, 90), Triple(-130, 500, 70), Triple(450, 540, 80), Triple(540, 510, 74))
    .flatMap { (x, y, h) -> pine(x, y, h, true) }

/** One curve per stop, starting from the camp. */
private val curves = listOf(
    listOf(66 to 512, 150 to 540, 330 to 528, 322 to 470), listOf(322 to 470, 314 to 420, 110 to 448, 100 to 392),
    listOf(100 to 392, 92 to 344, 268 to 366, 270 to 316), listOf(270 to 316, 272 to 276, 168 to 290, 186 to 236),
).map { c -> c.map { (x, y) -> Offset(x.toFloat(), y.toFloat()) } }

/** The day's meals in order along the trail; the last stop is the hut. */
private val stops = listOf(MealKind.BREAKFAST, MealKind.LUNCH, MealKind.SNACK, MealKind.DINNER)

private fun at(p: Float): Offset {
    val x = (p * 4).coerceIn(0f, 3.99999f)
    val q = curves[x.toInt()]
    val t = x - x.toInt()
    val u = 1 - t
    return q[0] * (u * u * u) + q[1] * (3 * u * u * t) + q[2] * (3 * u * t * t) + q[3] * (t * t * t)
}

private fun walk(p: Float) = Path().apply {
    for (i in 0..80) at(p * i / 80).let { if (i == 0) moveTo(it.x, it.y) else lineTo(it.x, it.y) }
}

private val route = walk(1f)

/** The hiker stands at the latest kind of meal logged today. It shows which meals are in, not a calorie goal. */
@Composable
fun Trail(logged: Set<MealKind>, modifier: Modifier = Modifier) {
    val reached = stops.indexOfLast { it in logged } + 1
    val p by animateFloatAsState(reached / 4f, tween(700), label = "hiker")
    val measurer = rememberTextMeasurer()
    // Sizes in the picture's own units, whatever the phone's text size: the scene has a description for screen readers.
    val sign = with(LocalDensity.current) { TextStyle(fontFamily = Overpass, fontWeight = FontWeight.ExtraBold, fontSize = 18f.toSp(), color = Ink) }
    val description = remember(logged) {
        if (logged.isEmpty()) "Mountain trail. No meals logged today."
        else "Mountain trail. Logged today: " + stops.filter { it in logged }.joinToString { it.label.lowercase() }
    }
    Canvas(modifier.clipToBounds().semantics { contentDescription = description }) {
        val s = min(size.width / WIDTH, size.height / HEIGHT)
        withTransform({
            translate((size.width - WIDTH * s) / 2, (size.height - HEIGHT * s) / 2)
            scale(s, s, Offset.Zero)
            translate(-LEFT, -TOP)
        }) { scene(p, logged, measurer, sign, rightEdge = (WIDTH + size.width / s) / 2) }
    }
}

private fun DrawScope.scene(p: Float, logged: Set<MealKind>, measurer: TextMeasurer, sign: TextStyle, rightEdge: Float) {
    fun fill(shapes: List<Shape>) = shapes.forEach { drawPath(it.path, it.color) }
    fun line(path: Path, color: Long, width: Float) =
        drawPath(path, Color(color), style = Stroke(width, cap = StrokeCap.Round, join = StrokeJoin.Round))

    drawCircle(Color(0xFFFFF6CF), 30f, Offset(322f, 156f))
    fill(back)
    fill(farPines)
    fill(listOf(ground))
    line(route, 0xFF2C7A45, 19f)
    line(route, 0xFFFFF4D6, 13f)
    if (p > 0f) line(walk(p), 0xFFFF4A33, 13f)
    fill(places)
    curves.dropLast(1).forEachIndexed { i, c ->
        translate(c[3].x, c[3].y) {
            drawOval(Color.White, Offset(-9f, -4f), Size(18f, 8f))
            drawLine(Color(0xFF3A2A22), Offset.Zero, Offset(0f, -34f), 3f, StrokeCap.Round)
            drawPath(flag, if (stops[i] in logged) Color(0xFFFF4A33) else Color.White)
        }
    }
    fill(nearPines)
    // Signs stand clear of the path and the hiker.
    val spots = listOf(Offset(338f, 484f), Offset(76f, 372f), Offset(298f, 300f), Offset(238f, 214f))
    stops.forEachIndexed { i, kind ->
        val text = measurer.measure(kind.label, sign)
        val box = Size(text.size.width + 14f, text.size.height + 4f)
        val left = if (i == 1) spots[i].x - box.width else spots[i].x
        val corner = Offset(min(left, rightEdge - box.width - 6f), spots[i].y)
        drawRoundRect(if (kind in logged) Sun else Color(0xFFFFF4D6), corner, box, CornerRadius(7f))
        drawText(text, topLeft = corner + Offset(7f, 4f))
    }
    val feet = at(p)
    translate(feet.x, feet.y) {
        drawOval(Color(0x59123A2B), Offset(-15f, -4f), Size(30f, 10f))
        line(legs, 0xFF1D2433, 6f)
        drawPath(pack, Color(0xFF1F4FD0))
        drawPath(coat, Color(0xFFFF4A33))
        line(arm, 0xFFD63420, 5f)
        line(stick, 0xFF5A3A22, 2.5f)
        drawCircle(Color(0xFFD99A6C), 9.5f, Offset(1f, -54f))
        drawPath(cap, Sun)
    }
}

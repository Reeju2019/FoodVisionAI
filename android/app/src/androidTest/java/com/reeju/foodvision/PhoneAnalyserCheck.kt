package com.reeju.foodvision

import android.content.Intent
import android.os.Bundle
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reeju.foodvision.nutrition.FoodDb
import com.reeju.foodvision.vision.PhoneAnalyser
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Test
import org.junit.runner.RunWith

/** Prints what the phone's own model makes of the images in androidTest/assets/food (not in git). */
@RunWith(AndroidJUnit4::class)
class PhoneAnalyserCheck {
    private val i = InstrumentationRegistry.getInstrumentation()
    private fun say(text: String) = i.sendStatus(0, Bundle().apply { putString("stream", "\n$text\n") })

    @Test fun lookAtPhotos() = runBlocking {
        // The model only answers for the app on screen.
        i.targetContext.startActivity(Intent(i.targetContext, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
        delay(2000)
        val db = FoodDb(i.targetContext.assets.open("foods.tsv").bufferedReader())
        val analyser = PhoneAnalyser()
        analyser.prepare { it?.let(::say) }
        for (name in i.context.assets.list("food").orEmpty()) {
            val start = SystemClock.elapsedRealtime()
            val out = runCatching {
                analyser.analyse(i.context.assets.open("food/$name").readBytes(), "", db) {}.items.joinToString("\n") { d ->
                    val n = d.food?.per100g ?: d.per100g!!
                    "${d.name} | ${d.query} | ${d.grams} g -> ${d.food?.name ?: "AI ESTIMATE"} ${n.kcal} = ${(n.kcal * d.grams / 100).toInt()} kcal"
                }
            }.getOrElse { "$it" }
            say("### $name (${SystemClock.elapsedRealtime() - start} ms)\n$out")
        }
    }
}

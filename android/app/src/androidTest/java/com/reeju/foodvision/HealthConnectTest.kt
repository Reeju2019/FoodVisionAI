package com.reeju.foodvision

import android.os.ParcelFileDescriptor
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reeju.foodvision.data.*
import com.reeju.foodvision.health.HealthConnectWriter
import com.reeju.foodvision.nutrition.*
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.time.Duration
import java.time.Instant
import java.util.UUID

/** Runs against the device's real Health Connect. It only touches the record it creates. */
@RunWith(AndroidJUnit4::class)
class HealthConnectTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val writer = HealthConnectWriter(context)

    @Before fun grant() {
        // Before Android 14 it is a separate app, which emulators lack.
        assumeTrue("needs Health Connect", writer.available())
        if (runBlocking { writer.ready() }) return
        listOf("WRITE_NUTRITION", "READ_NUTRITION").forEach {
            val fd = InstrumentationRegistry.getInstrumentation().uiAutomation
                .executeShellCommand("pm grant ${context.packageName} android.permission.health.$it")
            ParcelFileDescriptor.AutoCloseInputStream(fd).use { s -> s.readBytes() }
        }
        // Health Connect refuses writes for a moment after a shell grant. Granting on its own screen has no such delay.
        Thread.sleep(3000)
    }

    private fun item(grams: Double) = MealItem(
        "Rice", "rice", grams, grams, grams,
        Nutrients(130.0, 2.7, 28.0, 0.3, sodiumMg = 5.0), Source.USDA,
    )

    @Test fun writeUpdateDelete() = runBlocking {
        assertTrue(writer.ready())
        val time = Instant.now().minus(Duration.ofHours(1))
        val meal = Meal(UUID.randomUUID().toString(), "Round trip", MealKind.LUNCH, time, null, listOf(item(200.0)))
        suspend fun stored() = writer.read(time.minusSeconds(600), Instant.now().plusSeconds(60))
            .filter { it.metadata.clientRecordId == meal.id }
        try {
            writer.upsert(meal)
            stored().single().let {
                assertEquals("Round trip", it.name)
                assertEquals(260.0, it.energy!!.inKilocalories, 0.01)
                assertEquals(56.0, it.totalCarbohydrate!!.inGrams, 0.01)
                assertEquals(10.0, it.sodium!!.inMilligrams, 0.01)
                assertNull("unknown must stay unknown", it.dietaryFiber)
            }
            writer.upsert(meal)
            assertEquals("resending must not duplicate", 1, stored().size)

            val moved = time.minusSeconds(300)
            writer.upsert(meal.copy(items = listOf(item(100.0)), time = moved, version = 2))
            stored().single().let {
                assertEquals(130.0, it.energy!!.inKilocalories, 0.01)
                assertEquals(moved.epochSecond, it.startTime.epochSecond)
            }
        } finally {
            writer.delete(meal.id)
        }
        assertEquals(0, stored().size)
        writer.delete(meal.id) // deleting again must be harmless, since deletes are retried
    }

    @Test fun mealEatenNowIsAccepted() = runBlocking {
        val meal = Meal(UUID.randomUUID().toString(), "Now", MealKind.SNACK, Instant.now(), null, listOf(item(50.0)))
        writer.upsert(meal)
        writer.delete(meal.id)
    }
}

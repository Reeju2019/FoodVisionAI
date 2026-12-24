package com.reeju.foodvision

import android.os.Bundle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reeju.foodvision.health.HealthConnectWriter
import kotlinx.coroutines.runBlocking
import org.junit.Test
import org.junit.runner.RunWith
import java.time.Duration
import java.time.Instant

/** Prints this app's last two days of Health Connect meals, to check what the UI really wrote. */
@RunWith(AndroidJUnit4::class)
class HealthDump {
    @Test fun dump() = runBlocking {
        val i = InstrumentationRegistry.getInstrumentation()
        val rows = HealthConnectWriter(i.targetContext).read(Instant.now().minus(Duration.ofDays(2)), Instant.now().plusSeconds(60))
            .filter { it.metadata.dataOrigin.packageName == i.targetContext.packageName }
            .joinToString("\n") {
                "MEAL ${it.name} | ${it.startTime} | type ${it.mealType} | ${it.energy} | P ${it.protein} C ${it.totalCarbohydrate} " +
                    "F ${it.totalFat} | fibre ${it.dietaryFiber} | v${it.metadata.clientRecordVersion}"
            }
        i.sendStatus(0, Bundle().apply { putString("stream", "\n$rows\nEND\n") })
    }
}

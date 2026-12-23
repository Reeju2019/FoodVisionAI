package com.reeju.foodvision

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.reeju.foodvision.data.*
import com.reeju.foodvision.nutrition.*
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.time.Instant

@RunWith(AndroidJUnit4::class)
class MealStoreTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun savesEditsAndTracksSync() {
        val store = MealStore(context, null)
        val item = MealItem("Dal", "dal", 250.0, 200.0, 320.0, Nutrients(120.0, 7.0, 18.0, 2.5, fiber = 4.0), Source.USDA, "Dal", 1)
        val meal = Meal("a", "Dal", MealKind.DINNER, Instant.ofEpochMilli(1000), null, listOf(item))
        store.save(meal)
        assertEquals(listOf(meal), store.visible())
        store.save(meal.copy(version = 2))
        store.markSynced("a", 1)
        assertEquals("an older write must not hide a newer edit", 1, store.unsynced().size)
        store.markSynced("a", 2)
        assertEquals(0, store.unsynced().size)
        store.save(meal.copy(version = 2, sync = SyncState.DELETING))
        assertEquals(0, store.visible().size)
        assertEquals(1, store.unsynced().size)
        store.remove("a")
        assertEquals(0, store.unsynced().size)
    }

    @Test fun keyIsEncryptedAtRest() {
        val settings = Settings(context, "settings_test")
        settings.apiKey = "test-value-123"
        assertEquals("test-value-123", Settings(context, "settings_test").apiKey)
        val raw = context.getSharedPreferences("settings_test", 0).all.toString()
        assertFalse(raw.contains("test-value-123"))
        settings.apiKey = ""
        assertEquals("", settings.apiKey)
    }
}

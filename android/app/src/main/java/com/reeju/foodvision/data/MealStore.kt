package com.reeju.foodvision.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.reeju.foodvision.nutrition.MealItem
import kotlinx.serialization.json.Json
import java.time.Instant
import java.time.LocalTime

enum class MealKind(val label: String) {
    BREAKFAST("Breakfast"), LUNCH("Lunch"), DINNER("Dinner"), SNACK("Snack");

    companion object {
        fun at(t: LocalTime) = when (t.hour) {
            in 5..10 -> BREAKFAST
            in 11..14 -> LUNCH
            in 18..22 -> DINNER
            else -> SNACK
        }
    }
}

/** DELETING rows are hidden from the user and wait for the health record to be removed. */
enum class SyncState { PENDING, SYNCED, DELETING }

data class Meal(
    val id: String,
    val name: String,
    val kind: MealKind,
    val time: Instant,
    val photo: String?,
    val items: List<MealItem>,
    val version: Long = 1,
    val sync: SyncState = SyncState.PENDING,
)

class MealStore(context: Context, file: String? = "meals.db") : SQLiteOpenHelper(context, file, null, 1) {
    private val json = Json { ignoreUnknownKeys = true }

    override fun onCreate(db: SQLiteDatabase) = db.execSQL(
        "CREATE TABLE meals(id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, time INTEGER NOT NULL, " +
            "photo TEXT, items TEXT NOT NULL, version INTEGER NOT NULL, sync TEXT NOT NULL)",
    )

    override fun onUpgrade(db: SQLiteDatabase, from: Int, to: Int) = Unit

    fun save(m: Meal) {
        val v = ContentValues().apply {
            put("id", m.id); put("name", m.name); put("kind", m.kind.name); put("time", m.time.toEpochMilli())
            put("photo", m.photo); put("items", json.encodeToString(m.items)); put("version", m.version)
            put("sync", m.sync.name)
        }
        writableDatabase.insertWithOnConflict("meals", null, v, SQLiteDatabase.CONFLICT_REPLACE)
    }

    /** Only touches the row if it was not edited since [version] was sent. */
    fun markSynced(id: String, version: Long) = writableDatabase.execSQL(
        "UPDATE meals SET sync='SYNCED' WHERE id=? AND version=? AND sync='PENDING'", arrayOf<Any>(id, version),
    )

    fun remove(id: String) { writableDatabase.delete("meals", "id=?", arrayOf(id)) }

    fun visible() = query("sync!='DELETING'")
    fun unsynced() = query("sync!='SYNCED'")

    private fun query(where: String): List<Meal> =
        readableDatabase.rawQuery("SELECT * FROM meals WHERE $where ORDER BY time DESC", null).use { c ->
            buildList {
                while (c.moveToNext()) add(
                    Meal(
                        c.getString(0), c.getString(1), MealKind.valueOf(c.getString(2)), Instant.ofEpochMilli(c.getLong(3)),
                        c.getString(4), json.decodeFromString(c.getString(5)), c.getLong(6), SyncState.valueOf(c.getString(7)),
                    ),
                )
            }
        }
}

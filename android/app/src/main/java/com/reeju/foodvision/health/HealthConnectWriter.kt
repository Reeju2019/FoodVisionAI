package com.reeju.foodvision.health

import android.content.Context
import androidx.health.connect.client.HealthConnectClient
import androidx.health.connect.client.permission.HealthPermission
import androidx.health.connect.client.records.MealType
import androidx.health.connect.client.records.NutritionRecord
import androidx.health.connect.client.records.metadata.Device
import androidx.health.connect.client.records.metadata.Metadata
import androidx.health.connect.client.request.ReadRecordsRequest
import androidx.health.connect.client.time.TimeRangeFilter
import androidx.health.connect.client.units.Energy
import androidx.health.connect.client.units.Mass
import com.reeju.foodvision.data.Meal
import com.reeju.foodvision.data.MealKind
import com.reeju.foodvision.nutrition.total
import java.time.Instant
import java.time.ZoneId

class HealthConnectWriter(private val context: Context) : HealthWriter {
    private val client by lazy { HealthConnectClient.getOrCreate(context) }

    fun available() = HealthConnectClient.getSdkStatus(context) == HealthConnectClient.SDK_AVAILABLE

    /** Before Android 14, Health Connect is a separate app that may be missing or too old. */
    fun installable() = HealthConnectClient.getSdkStatus(context) == HealthConnectClient.SDK_UNAVAILABLE_PROVIDER_UPDATE_REQUIRED

    override suspend fun ready() =
        available() && WRITE in client.permissionController.getGrantedPermissions()

    override suspend fun upsert(meal: Meal) {
        client.insertRecords(listOf(meal.toRecord()))
    }

    override suspend fun delete(mealId: String) {
        client.deleteRecords(NutritionRecord::class, emptyList(), listOf(mealId))
    }

    suspend fun read(from: Instant, to: Instant): List<NutritionRecord> =
        client.readRecords(ReadRecordsRequest(NutritionRecord::class, TimeRangeFilter.between(from, to))).records

    companion object {
        val WRITE = HealthPermission.getWritePermission(NutritionRecord::class)
        val PERMISSIONS = setOf(WRITE, HealthPermission.getReadPermission(NutritionRecord::class))
    }
}

fun Meal.toRecord(now: Instant = Instant.now()): NutritionRecord {
    val n = requireNotNull(items.total()) { "A meal needs at least one item" }
    val end = minOf(time.plusSeconds(60), now)
    val start = end.minusSeconds(60)
    val zone = ZoneId.systemDefault().rules
    fun g(v: Double?) = v?.let(Mass::grams)
    fun mg(v: Double?) = v?.let(Mass::milligrams)
    return NutritionRecord(
        startTime = start, startZoneOffset = zone.getOffset(start),
        endTime = end, endZoneOffset = zone.getOffset(end),
        metadata = Metadata.manualEntry(
            clientRecordId = id, clientRecordVersion = version, device = Device(type = Device.TYPE_PHONE),
        ),
        name = name,
        mealType = when (kind) {
            MealKind.BREAKFAST -> MealType.MEAL_TYPE_BREAKFAST
            MealKind.LUNCH -> MealType.MEAL_TYPE_LUNCH
            MealKind.DINNER -> MealType.MEAL_TYPE_DINNER
            MealKind.SNACK -> MealType.MEAL_TYPE_SNACK
        },
        energy = Energy.kilocalories(n.kcal),
        protein = g(n.protein), totalCarbohydrate = g(n.carbs), totalFat = g(n.fat),
        dietaryFiber = g(n.fiber), sugar = g(n.sugar), saturatedFat = g(n.satFat),
        sodium = mg(n.sodiumMg), potassium = mg(n.potassiumMg), calcium = mg(n.calciumMg),
        iron = mg(n.ironMg), cholesterol = mg(n.cholesterolMg), vitaminC = mg(n.vitaminCMg),
    )
}

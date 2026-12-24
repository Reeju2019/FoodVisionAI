package com.reeju.foodvision.health

import com.reeju.foodvision.data.Meal

/** Destination for saved meals. A Samsung Health Data SDK writer can be added behind this. */
interface HealthWriter {
    suspend fun ready(): Boolean
    /** Creates the record, or replaces it when [Meal.version] is higher than the stored one. */
    suspend fun upsert(meal: Meal)
    suspend fun delete(mealId: String)
}

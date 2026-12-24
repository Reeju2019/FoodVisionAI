package com.reeju.foodvision.nutrition

import kotlinx.serialization.Serializable

/** Null means unknown. It must never be shown or stored as zero. */
@Serializable
data class Nutrients(
    val kcal: Double,
    val protein: Double,
    val carbs: Double,
    val fat: Double,
    val fiber: Double? = null,
    val sugar: Double? = null,
    val satFat: Double? = null,
    val sodiumMg: Double? = null,
    val potassiumMg: Double? = null,
    val calciumMg: Double? = null,
    val ironMg: Double? = null,
    val cholesterolMg: Double? = null,
    val vitaminCMg: Double? = null,
) {
    private fun combine(o: Nutrients, f: (Double, Double) -> Double): Nutrients {
        fun opt(a: Double?, b: Double?) = if (a == null || b == null) null else f(a, b)
        return Nutrients(
            f(kcal, o.kcal), f(protein, o.protein), f(carbs, o.carbs), f(fat, o.fat),
            opt(fiber, o.fiber), opt(sugar, o.sugar), opt(satFat, o.satFat), opt(sodiumMg, o.sodiumMg),
            opt(potassiumMg, o.potassiumMg), opt(calciumMg, o.calciumMg), opt(ironMg, o.ironMg),
            opt(cholesterolMg, o.cholesterolMg), opt(vitaminCMg, o.vitaminCMg),
        )
    }

    /** One unknown makes the total unknown: a partial sum would understate the meal. */
    operator fun plus(o: Nutrients) = combine(o) { a, b -> a + b }

    fun forGrams(grams: Double) = combine(this) { a, _ -> a * grams / 100.0 }
}

enum class Source { USDA, AI_ESTIMATE }

@Serializable
data class MealItem(
    val name: String,
    val query: String,
    val grams: Double,
    val gramsLow: Double,
    val gramsHigh: Double,
    val per100g: Nutrients,
    val source: Source,
    val matchName: String? = null,
    val fdcId: Int? = null,
    /** The model's own figures, kept so the user can switch away from a wrong match. */
    val estimate: Nutrients? = null,
) {
    val nutrients get() = per100g.forGrams(grams)
}

fun List<MealItem>.total(): Nutrients? = map { it.nutrients }.reduceOrNull(Nutrients::plus)

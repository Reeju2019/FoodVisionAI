package com.reeju.foodvision.nutrition

import com.reeju.foodvision.nutrition.FoodDb.Companion.isSauce
import java.io.BufferedReader
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln

class Food(val fdcId: Int, val name: String, val per100g: Nutrients, val tokens: Set<String>) {
    /** USDA names lead with what the food is: "Topping from cheese pizza" is a topping, not a pizza. */
    val head: String? = tokens.firstOrNull()
    val isSauce = isSauce(name)
}

class Match(val food: Food, val score: Double)

/** USDA FoodData Central table, held in memory. Plain Kotlin so it can be tested without a device. */
class FoodDb(reader: BufferedReader) {
    val foods: List<Food> = reader.useLines { lines ->
        lines.drop(1).filter { it.isNotBlank() }.map { line ->
            val c = line.split('\t')
            fun v(i: Int) = c.getOrNull(i)?.toDoubleOrNull()
            Food(
                c[0].toInt(), c[2],
                Nutrients(
                    v(3)!!, v(4)!!, v(5)!!, v(6)!!, v(7), v(8), v(9), v(10), v(11), v(12), v(13), v(14), v(15),
                ),
                tokenize(c[2]),
            )
        }.toList()
    }

    private val frequency = HashMap<String, Int>().apply {
        foods.forEach { f -> f.tokens.forEach { merge(it, 1, Int::plus) } }
    }

    private fun weight(token: String) = ln((foods.size + 1.0) / ((frequency[token] ?: 0) + 1.0))

    fun search(query: String, limit: Int = 20, expected: Nutrients? = null): List<Match> {
        val wanted = tokenize(query)
        if (wanted.isEmpty()) return emptyList()
        val wantsSauce = isSauce(query)
        val wantedWeight = wanted.sumOf(::weight)
        return foods.asSequence().mapNotNull { food ->
            val shared = food.tokens.filter { it in wanted }
            if (shared.isEmpty()) return@mapNotNull null
            val sharedWeight = shared.sumOf(::weight)
            val recall = sharedWeight / wantedWeight
            val precision = sharedWeight / food.tokens.sumOf(::weight)
            var score = 0.7 * recall + 0.3 * precision
            if (food.tokens.any { it in UNUSUAL && it !in wanted }) score *= 0.8
            if (food.head !in wanted && food.head !in CATEGORY) score *= 0.75
            if (food.isSauce && !wantsSauce) score *= 0.75
            if (expected != null) score *= 0.35 + 0.65 * agreement(food.per100g, expected)
            Match(food, score)
        }.sortedByDescending { it.score }.take(limit).toList()
    }

    /** The best match, or null when nothing is convincing enough to replace the estimate. */
    fun match(query: String, expected: Nutrients): Match? =
        search(query, 1, expected).firstOrNull()?.takeIf { it.score >= THRESHOLD }

    /**
     * Matches on words alone, for a model whose nutrition figures cannot be trusted. The name decides; the
     * description only separates close entries.
     */
    fun matchByName(name: String, description: String): Match? =
        // "Chicken" alone would otherwise tie with nuggets, soup and dozens of cuts.
        foods.takeIf { name.trim().lowercase() == "chicken" && "raw" !in tokenize(description) }?.firstOrNull { it.name == PLAIN_CHICKEN }?.let { Match(it, 1.0) } ?:
        // "Pasta with broccoli and peas" is still pasta: closer to the truth than a small model's calorie guess.
        findByName(name, description) ?: name.split(" with ", " and ", "/", "(").first().takeIf { it != name }?.let { findByName(it, "") }

    private fun findByName(name: String, description: String): Match? {
        val alias = ALIAS.entries.firstOrNull { it.key in name.lowercase() }?.value
        val named = tokenize(alias ?: name)
        val described = if (alias != null) emptySet() else tokenize(description) - named
        if (named.none { it in frequency }) return null
        val weights = named.associateWith { weight(it) * if (it in FILLER) 0.3 else 1.0 } +
            described.associateWith { weight(it) * if (it in FILLER) 0.1 else 0.3 }
        val total = weights.values.sum()
        val cooked = described.any { it in COOKED }
        val fresh = described.any { it in FRESH }
        return foods.asSequence().filter { f -> f.tokens.any { it in named } }.map { food ->
            val recall = weights.entries.sumOf { if (it.key in food.tokens) it.value else 0.0 } / total
            val precision = food.tokens.sumOf { if (it in weights) weight(it) else 0.0 } / food.tokens.sumOf(::weight)
            var score = 0.7 * recall + 0.3 * precision
            if (food.tokens.any { it !in weights && (it in UNUSUAL && it != "raw" || it in ODD_VARIANT) }) score *= 0.75
            if (food.head !in named && food.head !in CATEGORY && food.head !in BROAD) score *= 0.7
            if (food.isSauce && "sauce" !in named) score *= 0.7
            if (food.head == "soup" && "soup" !in named) score *= 0.7
            if (cooked && "raw" in food.tokens) score *= 0.75
            if (fresh && !cooked && "cooked" in food.tokens) score *= 0.75
            if ("no" in food.tokens && "no" !in weights) score *= 0.75
            if (food.name.endsWith(", NFS")) score *= 1.05
            Match(food, score)
        }.maxByOrNull { it.score }?.takeIf { it.score >= THRESHOLD }
    }

    companion object {
        const val THRESHOLD = 0.6

        private const val PLAIN_CHICKEN = "Chicken, broilers or fryers, meat only, cooked, roasted"

        /** Dishes the USDA table does not know, and what it calls the nearest one. */
        private val ALIAS = mapOf(
            "currywurst" to "bratwurst", "schnitzel" to "veal leg top round separable lean and fat cooked pan-fried breaded", "döner" to "gyro sandwich",
            "doner" to "gyro sandwich", "kebab" to "gyro sandwich", "cutlet" to "veal leg top round separable lean and fat cooked pan-fried breaded",
            "cherry tomato" to "tomatoes raw", "hamburger bun" to "roll white hamburger bun", "burger" to "hamburger on white bun", "pommes" to "french fries",
        )
        private val FILLER = setOf(
            "slice", "sliced", "piece", "cooked", "fresh", "food", "vegetable", "fruit", "drink", "dish", "meat", "savory",
            "filling", "likely", "plain", "small", "large", "whole", "served", "topped", "side", "fried",
        )
        private val COOKED = setOf("cooked", "boiled", "fried", "grilled", "roasted", "baked")
        private val FRESH = setOf("fresh", "raw", "slice", "sliced", "vegetable", "fruit", "salad")
        private val ODD_VARIANT = setOf("ingredient", "stuffed", "puffed", "bran", "flour", "juice", "skin", "only", "meatless", "fruit")
        private val BROAD = setOf("coffee", "pork", "beef", "chicken", "pasta")

        /** 1 when energy and macros agree, falling towards 0. Offsets stop tiny values dominating. */
        fun agreement(a: Nutrients, b: Nutrients): Double {
            val energy = ln((a.kcal + 15) / (b.kcal + 15))
            val difference = abs(a.protein - b.protein) + abs(a.carbs - b.carbs) + abs(a.fat - b.fat)
            val size = (a.protein + a.carbs + a.fat + b.protein + b.carbs + b.fat) / 2 + 8
            return exp(-2 * energy * energy - 0.7 * difference / size)
        }

        /** Generic leading words that say nothing against a match: "Fish, salmon", "Cheese, gouda". */
        private val CATEGORY = setOf(
            "fish", "cheese", "bread", "nut", "seed", "fast", "drink", "soft", "beverage", "soup", "candy", "alcoholic",
            "crustacean", "mollusk", "snack", "cereal", "cookie", "sausage", "egg", "milk", "spice", "oil", "sauce", "salad",
        )

        private val STOP = setOf(
            "with", "and", "of", "the", "in", "a", "or", "nfs", "ns", "as", "to", "made", "from", "type", "for", "style",
        )
        private val UNUSUAL = setOf(
            "baby", "infant", "babyfood", "toddler", "dehydrated", "powder", "dry", "mix", "raw", "unprepared", "imitation",
            "canned", "frozen", "light", "diet", "reduced", "restaurant", "fast", "school",
        )

        /** "Spaghetti sauce with meat" is a sauce; "spaghetti with meat sauce" is not. */
        fun isSauce(name: String) = name.lowercase().split(",", " with ").first().trim().endsWith("sauce")

        fun tokenize(text: String): Set<String> =
            text.lowercase().split(Regex("[^\\p{L}]+")).filter { it.length > 1 && it !in STOP }.map(::stem).toSet()

        private fun stem(w: String) = when {
            w.length > 4 && w.endsWith("ies") -> w.dropLast(3) + "y"
            w.length > 4 && w.endsWith("oes") -> w.dropLast(2)
            w.length > 3 && w.endsWith("s") && !w.endsWith("ss") && !w.endsWith("us") -> w.dropLast(1)
            else -> w
        }
    }
}

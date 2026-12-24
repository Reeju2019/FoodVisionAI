package com.reeju.foodvision

import com.reeju.foodvision.nutrition.FoodDb
import com.reeju.foodvision.nutrition.Nutrients
import org.junit.Assert.*
import org.junit.Test
import java.io.File

class FoodDbTest {
    private val db = FoodDb(File("src/main/assets/foods.tsv").bufferedReader())

    // query | model's kcal, protein, carbs, fat per 100 g | any of these words | never this
    private val cases = """
        rice, white, cooked|130 2.7 28 0.3|rice|
        chicken curry|130 10 6 7|curry|
        dal, cooked|120 7 18 2.5|dal|
        samosa|290 5 32 16|samosa|
        biryani with chicken|150 8 17 5|biryani|
        bread, naan|290 9 50 6|naan|
        chapati or roti|290 9 50 7|roti|
        palak paneer|130 6 6 9|paneer|
        bratwurst, cooked|310 13 3 28|bratwurst|
        sauerkraut|20 1 4 0.1|sauerkraut|
        potato salad, german style|120 2.5 17 4.5|potato|
        pretzel, soft|320 9 66 3|pretzel|
        bread, rye|255 8.5 48 3.3|rye|
        potatoes, french fries|300 3.5 40 14|fries|
        potato, boiled|87 2 20 0.1|potato|
        pizza, cheese|266 11 33 10|pizza|topping
        spaghetti with meat sauce|130 7 16 4|pasta,spaghetti|spaghetti sauce
        pasta, cooked|155 6 31 1|pasta|
        lasagna with meat|140 9 12 6|lasagna|
        egg, whole, fried|195 13.6 0.8 15|egg|
        egg, whole, boiled|155 12.6 1.1 10.6|egg|
        salmon, cooked|200 22 0 12|salmon|nugget
        chicken breast, grilled|165 31 0 3.6|chicken|
        beef steak, grilled|240 26 0 15|beef|
        cucumber, raw|15 0.7 3.6 0.1|cucumber|
        tomatoes, raw|18 0.9 3.9 0.2|tomato|
        broccoli, cooked|40 2.5 7 0.5|broccoli|
        banana, raw|90 1.1 23 0.3|banana|
        apple, raw|52 0.3 14 0.2|apple|
        strawberries, raw|33 0.7 8 0.3|strawberr|
        yogurt, plain, whole milk|61 3.5 4.7 3.3|yogurt|
        cheese, gouda|356 25 2 27|gouda|
        oatmeal, cooked|80 2.5 14 1.5|oat|
        croissant|406 8 46 21|croissant|
        doughnut, glazed|410 5 50 22|doughnut|
        ice cream, vanilla|207 3.5 24 11|ice cream|
        chocolate cake with icing|390 4 55 17|cake|doughnut
        beer|43 0.5 3.6 0|beer|
        orange juice|45 0.7 10 0.2|orange|
        coffee with milk|20 1 1.6 1|coffee|
        cola soft drink|42 0 10.6 0|cola|
        hamburger with bun|260 14 24 12|burger|roll
        sushi roll|145 5 28 1.5|sushi|
        hummus|200 7 16 13|hummus|
        oil, olive|884 0 0 100|olive|
        butter, salted|717 0.9 0.1 81|butter|
    """.trimIndent().lines().map { it.split('|') }

    private fun nutrients(text: String) = text.split(' ').map(String::toDouble).let { (k, p, c, f) -> Nutrients(k, p, c, f) }

    @Test fun `common foods match the right entry at a sane energy`() {
        val bad = cases.mapNotNull { (query, values, words, never) ->
            val expected = nutrients(values)
            val top = db.search(query, 1, expected).first()
            val name = top.food.name.lowercase()
            println("%-28s %4.0f -> %.2f %s (%.0f)".format(query, expected.kcal, top.score, top.food.name, top.food.per100g.kcal))
            val ok = top.score >= FoodDb.THRESHOLD && words.split(',').any { it in name } &&
                (never.isEmpty() || never !in name) && top.food.per100g.kcal in expected.kcal * 0.6 - 15..expected.kcal * 1.6 + 15
            if (ok) null else query
        }
        assertEquals("Wrong or missing", emptyList<String>(), bad)
    }

    @Test fun `nonsense and contradictions fall back to the estimate`() {
        assertNull(db.match("zxqv", nutrients("100 5 10 5")))
        assertNull(db.match("", nutrients("100 5 10 5")))
        val butter = db.search("butter", 1, nutrients("40 1 8 0")).first()
        assertTrue("matched ${butter.food.name} ${butter.score}", butter.score < FoodDb.THRESHOLD)
        val dish = db.search("butter chicken", 1, nutrients("150 11 5 9")).first()
        assertTrue("matched ${dish.food.name} ${dish.score}", dish.score < FoodDb.THRESHOLD || "chicken" in dish.food.name.lowercase())
    }

    @Test fun `unknown nutrients stay unknown`() {
        val a = Nutrients(100.0, 1.0, 1.0, 1.0, fiber = 2.0)
        val b = Nutrients(50.0, 1.0, 1.0, 1.0)
        assertEquals(150.0, (a + b).kcal, 1e-9)
        assertNull((a + b).fiber)
        assertEquals(3.0, a.forGrams(150.0).fiber!!, 1e-9)
    }
}

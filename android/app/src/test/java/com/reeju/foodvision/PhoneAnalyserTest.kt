package com.reeju.foodvision

import com.reeju.foodvision.nutrition.FoodDb
import com.reeju.foodvision.vision.PhoneAnalyser.Companion.parse
import com.reeju.foodvision.vision.PhoneAnalyser.Companion.parseEstimate
import com.reeju.foodvision.vision.VisionException
import org.junit.Assert.*
import org.junit.Test
import java.io.File

class PhoneAnalyserTest {
    @Test fun `reads rows and ignores chatter, headings and repeats`() {
        val items = parse("Here you go:\nname | description | grams\n| rice | white rice | 200 g |\n* Curry | yellow curry | 250\nRice | white rice | 200\nx | cut o")
        assertEquals(listOf("Rice", "Curry"), items.map { it.name })
        assertEquals(200.0, items[0].grams, 0.0)
        assertEquals(120.0, items[0].gramsLow, 1e-9)
    }

    @Test fun `parts of a burger are not counted twice, side dishes are kept`() {
        val burger = "Burger | beef patty with cheese, bun, lettuce | 350\nBun | sesame seed bun | 150\nCheese | slice | 50\nFrench fries | fried | 150"
        assertEquals(listOf("Burger", "French fries"), parse(burger).map { it.name })
        assertEquals(2, parse("Curry | curry with rice | 250\nRice | white rice | 200").size)
    }

    @Test fun `unusable answers are refused`() {
        listOf("NONE", "", "It looks tasty!", "x | x | 0", "x | x | -5", "spoon | metal | N/A").forEach {
            assertThrows(VisionException::class.java) { parse(it) }
        }
    }

    @Test fun `estimates must be possible`() {
        assertEquals(160.0, parseEstimate("160 | 4 | 25 | 5")!!.kcal, 0.0)
        // Real figures from the phone's model for cooked chicken: energy and macros disagree.
        listOf("250 | 35 | 25 | 15", "900 | 1 | 1 | 1", "100 | 60 | 60 | 1", "about 200", "", "1 | 2 | 3").forEach { assertNull(it, parseEstimate(it)) }
    }

    /** Names and descriptions are the phone model's real answers for test photos, except the last block. */
    @Test fun `foods match by name at a sane energy`() {
        val db = FoodDb(File("src/main/assets/foods.tsv").bufferedReader())
        val bad = """
            Banana|banana, fruit|89
            Rice|cooked rice|130
            Rice|white rice|130
            Potatoes|boiled potatoes|100
            Cucumber|vegetable|15
            Eggs|fried egg|196
            Tomatoes|sliced tomatoes|18
            Bacon|cooked meat|500
            Sausage|cooked sausage|320
            Hamburger|ground beef patty with cheese and lettuce on a bun|270
            Cheese|slice of American cheese|330
            Lettuce|leafy green vegetable|15
            Latte|coffee drink with milk and foam|45
            French fries|french fries, fried|260
            Curry|yellow curry with sauce|110
            Pancakes|pancakes|240
            Walnuts|nuts|650
            Pizza|pizza with tomato sauce and cheese|270
            Feta cheese|cheese|265
            Red onion|vegetable|42
            Bell pepper|vegetable|28
            Olive|fruit|120
            Samosas|fried pastry with savory filling|290
            Lemon|citrus fruit|30
            Pasta with vegetables|pasta with sauce and broccoli|120
            Currywurst|sausage with curry ketchup|310
            Schnitzel|breaded pork cutlet, fried|280
            Döner kebab|meat in flatbread with salad|200
            Dal|lentil dal, cooked|120
            Chicken biryani|spiced rice with chicken|130
            Naan|flatbread|290
            Baked beans|beans in tomato sauce|95
            Salmon|grilled salmon fillet|220
            Beer|glass of beer|43
            Chicken|cooked chicken pieces|190
            Cherry tomatoes|cherry tomatoes|20
            Burger|beef patty with cheese, bun, lettuce|270
            Breaded cutlet|breaded meat, likely chicken or pork, fried|250
            Pasta with broccoli and peas|pasta with sauce, broccoli, and peas|130
        """.trimIndent().lines().mapNotNull { line ->
            val (name, description, kcal) = line.split('|')
            val food = db.matchByName(name, description)?.food
            println("%-24s %s -> %s (%.0f)".format(name, kcal, food?.name, food?.per100g?.kcal))
            val e = kcal.toDouble()
            if (food != null && food.per100g.kcal in e * 0.65 - 12..e * 1.5 + 12) null else "$name -> ${food?.name}"
        }
        assertEquals("Wrong or missing", emptyList<String>(), bad)
        listOf("Prawn roll" to "rolled prawn with sauce", "Zxqv" to "zxqv", "" to "").forEach { (n, d) ->
            assertNull(n, db.matchByName(n, d)?.food?.name)
        }
    }
}

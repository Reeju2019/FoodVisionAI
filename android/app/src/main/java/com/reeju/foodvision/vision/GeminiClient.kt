package com.reeju.foodvision.vision

import com.reeju.foodvision.nutrition.Food
import com.reeju.foodvision.nutrition.Nutrients
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.runInterruptible
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.addJsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import java.io.InterruptedIOException
import java.util.Base64
import java.util.concurrent.TimeUnit

/** A failure with a message that can be shown to the user as it is. */
class VisionException(message: String, cause: Throwable? = null) : Exception(message, cause)

data class DetectedItem(
    val name: String, val query: String,
    val grams: Double, val gramsLow: Double, val gramsHigh: Double,
    /** The model's own figures. Null when [food] was already chosen from the USDA table. */
    val per100g: Nutrients?,
    val food: Food? = null,
)

data class Detection(val dish: String, val items: List<DetectedItem>, val skipped: Int)

class GeminiClient(
    private val baseUrl: String,
    private val http: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS).readTimeout(120, TimeUnit.SECONDS).callTimeout(150, TimeUnit.SECONDS).build(),
    private val retryDelayMs: Long = 2000,
) {
    suspend fun analyse(jpeg: ByteArray, note: String, apiKey: String, model: String): Detection {
        if (apiKey.isBlank()) throw VisionException("Add your Gemini API key in Settings first.")
        val request = Request.Builder()
            .url("$baseUrl/v1beta/interactions")
            .header("x-goog-api-key", apiKey)
            .header("Api-Revision", "2026-05-20")
            .post(body(jpeg, note, model).toString().toRequestBody("application/json".toMediaType()))
            .build()
        var (code, text) = send(request)
        if (code == 500 || code == 503) {
            delay(retryDelayMs)
            send(request).let { code = it.first; text = it.second }
        }
        if (code != 200) throw VisionException(errorMessage(code, text, model))
        return parse(text)
    }

    private suspend fun send(request: Request): Pair<Int, String> = try {
        runInterruptible(Dispatchers.IO) { http.newCall(request).execute().use { it.code to it.body.string() } }
    } catch (e: InterruptedIOException) {
        throw VisionException("Gemini took too long to answer. Try again, or use the phone's own AI in Settings.", e)
    } catch (e: IOException) {
        throw VisionException("Could not reach Gemini. Check your connection and try again.", e)
    }

    private fun errorMessage(code: Int, text: String, model: String): String {
        val detail = runCatching {
            // The live service wraps errors in a list, although the documentation shows a plain object.
            val root = json.parseToJsonElement(text)
            (if (root is JsonArray) root.first() else root).jsonObject["error"]!!.jsonObject["message"]!!.jsonPrimitive.content
        }.getOrNull()?.take(200)
        return when {
            code == 401 || code == 403 || detail?.contains("API key", ignoreCase = true) == true ->
                "Gemini rejected the API key. Check it in Settings."
            code == 404 -> "Gemini does not offer the model \"$model\" to this key. Change it in Settings."
            code == 429 -> "Gemini's request limit is used up for now. Try again later."
            code >= 500 -> "Gemini is having problems (error $code). Try again shortly."
            else -> "Gemini refused the request (error $code)" + (detail?.let { ": $it" } ?: ".")
        }
    }

    private fun body(jpeg: ByteArray, note: String, model: String): JsonObject = buildJsonObject {
        put("model", model)
        put("store", false)
        putJsonArray("input") {
            addJsonObject {
                put("type", "text")
                put("text", if (note.isBlank()) PROMPT else "$PROMPT\n\nThe person eating adds: \"${note.trim().take(300)}\"")
            }
            addJsonObject {
                put("type", "image")
                put("data", Base64.getEncoder().encodeToString(jpeg))
                put("mime_type", "image/jpeg")
            }
        }
        // Recognising a meal needs little reasoning, and long thinking can outlast the timeout.
        putJsonObject("generation_config") { put("thinking_level", "low") }
        putJsonObject("response_format") {
            put("type", "text")
            put("mime_type", "application/json")
            put("schema", SCHEMA)
        }
    }

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        private const val PROMPT =
            "Identify what is being eaten or drunk in this photo and estimate how much of it there is. " +
                "List separately served foods as separate items (rice, curry, salad, drink), but keep one cooked dish as one item. " +
                "Include sauces, dressings, butter and visible oil as items when they are not part of a dish. " +
                "Estimate the edible weight in grams as served, using plates, cutlery, hands and packaging for scale. " +
                "grams_low and grams_high should be a range you are about 80% sure of; be wide when depth or scale is unclear. " +
                "search_query is a short English description in the wording of the USDA food database, including the cooking " +
                "state, for example \"rice, white, cooked\", \"chicken curry\" or \"bread, rye\". " +
                "The per-100 g values are your best estimate for the food as served. " +
                "Count everything visible unless the person says otherwise. " +
                "If there is no food or drink, set is_food to false and return no items."

        private val SCHEMA: JsonElement = Json.parseToJsonElement(
            """{"type":"object","properties":{
              "is_food":{"type":"boolean"},
              "dish_name":{"type":"string","description":"Short name for the whole meal"},
              "items":{"type":"array","items":{"type":"object","properties":{
                "name":{"type":"string","description":"Everyday name shown to the user"},
                "search_query":{"type":"string"},
                "grams":{"type":"number"},"grams_low":{"type":"number"},"grams_high":{"type":"number"},
                "kcal_per_100g":{"type":"number"},"protein_per_100g":{"type":"number"},
                "carbs_per_100g":{"type":"number"},"fat_per_100g":{"type":"number"}},
                "required":["name","search_query","grams","grams_low","grams_high","kcal_per_100g","protein_per_100g","carbs_per_100g","fat_per_100g"]}}},
              "required":["is_food","dish_name","items"]}""",
        )

        fun parse(response: String): Detection {
            val answer = try {
                val root = json.parseToJsonElement(response).jsonObject
                val text = root["steps"]?.jsonArray.orEmpty()
                    .map { it.jsonObject }
                    .lastOrNull { it["type"]?.jsonPrimitive?.content == "model_output" }
                    ?.get("content")?.jsonArray.orEmpty()
                    .map { it.jsonObject }
                    .filter { it["type"]?.jsonPrimitive?.content == "text" }
                    .joinToString("") { it["text"]!!.jsonPrimitive.content }
                if (text.isBlank()) throw VisionException("Gemini gave no answer for this photo. Try another one.")
                json.decodeFromString<Answer>(text)
            } catch (e: SerializationException) {
                throw VisionException("Gemini's answer could not be read. Try again.", e)
            } catch (e: IllegalArgumentException) {
                throw VisionException("Gemini's answer could not be read. Try again.", e)
            }
            if (!answer.isFood) throw VisionException("No food found in this photo.")
            val items = answer.items.mapNotNull(AnswerItem::toDetected)
            if (items.isEmpty()) throw VisionException("No food could be measured in this photo. Try a clearer one.")
            return Detection(answer.dish.ifBlank { items.first().name }.take(80), items, answer.items.size - items.size)
        }
    }
}

@Serializable
private class Answer(
    @SerialName("is_food") val isFood: Boolean,
    @SerialName("dish_name") val dish: String = "",
    val items: List<AnswerItem> = emptyList(),
)

@Serializable
private class AnswerItem(
    val name: String,
    @SerialName("search_query") val query: String,
    val grams: Double,
    @SerialName("grams_low") val low: Double,
    @SerialName("grams_high") val high: Double,
    @SerialName("kcal_per_100g") val kcal: Double,
    @SerialName("protein_per_100g") val protein: Double,
    @SerialName("carbs_per_100g") val carbs: Double,
    @SerialName("fat_per_100g") val fat: Double,
) {
    /** Null when the numbers are impossible; the caller tells the user how many were skipped. */
    fun toDetected(): DetectedItem? {
        val macros = listOf(protein, carbs, fat)
        if (name.isBlank() || grams !in 1.0..3000.0 || kcal !in 0.0..900.0 || macros.any { it !in 0.0..100.0 }) return null
        return DetectedItem(
            name.trim().take(80), query.ifBlank { name }, grams,
            low.coerceIn(0.0, grams), high.coerceIn(grams, 5000.0), Nutrients(kcal, protein, carbs, fat),
        )
    }
}

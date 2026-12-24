package com.reeju.foodvision

import com.reeju.foodvision.vision.GeminiClient
import com.reeju.foodvision.vision.VisionException
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.*
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import org.junit.*
import org.junit.Assert.*

class GeminiClientTest {
    private val server = MockWebServer()
    @Before fun start() = server.start()
    @After fun stop() = server.close()

    private fun item(grams: Double = 200.0, kcal: Double = 130.0) =
        """{"name":"Rice","search_query":"rice, white, cooked","grams":$grams,"grams_low":150,"grams_high":260,"kcal_per_100g":$kcal,"protein_per_100g":2.7,"carbs_per_100g":28,"fat_per_100g":0.3}"""

    private fun wrap(text: String) = buildJsonObject {
        put("status", "completed")
        putJsonArray("steps") {
            addJsonObject { put("type", "thought") }
            addJsonObject {
                put("type", "model_output")
                putJsonArray("content") { addJsonObject { put("type", "text"); put("text", text) } }
            }
        }
    }.toString()

    private fun food(vararg items: String) = wrap("""{"is_food":true,"dish_name":"Rice bowl","items":[${items.joinToString()}]}""")
    private fun reply(code: Int, body: String) = server.enqueue(MockResponse.Builder().code(code).body(body).build())
    private fun call(key: String = "k") = runBlocking {
        GeminiClient(server.url("/").toString().trimEnd('/'), retryDelayMs = 1).analyse(byteArrayOf(1, 2), "ate half", key, "m")
    }
    private fun failure(block: () -> Unit) = assertThrows(VisionException::class.java) { block() }.message!!

    @Test fun `sends photo, note and schema, and reads the answer`() {
        reply(200, food(item()))
        val d = call()
        assertEquals("Rice bowl", d.dish)
        assertEquals(200.0, d.items.single().grams, 0.0)
        val r = server.takeRequest()
        assertEquals("k", r.headers["x-goog-api-key"])
        assertFalse("key must not be in the URL", r.url.toString().contains("k="))
        val sent = Json.parseToJsonElement(r.body!!.utf8()).jsonObject
        assertFalse(sent["store"]!!.jsonPrimitive.boolean)
        val input = sent["input"]!!.jsonArray
        assertTrue("ate half" in input[0].jsonObject["text"]!!.jsonPrimitive.content)
        assertEquals("AQI=", input[1].jsonObject["data"]!!.jsonPrimitive.content)
        assertNotNull(sent["response_format"]!!.jsonObject["schema"])
    }

    @Test fun `impossible items are dropped and counted`() {
        reply(200, food(item(), item(grams = 0.0), item(kcal = 5000.0)))
        val d = call()
        assertEquals(1, d.items.size)
        assertEquals(2, d.skipped)
    }

    @Test fun `failures never produce nutrition`() {
        reply(200, wrap("""{"is_food":false,"dish_name":"","items":[]}"""))
        assertTrue("No food" in failure { call() })
        reply(200, food(item(grams = -1.0))); failure { call() }
        reply(200, wrap("not json")); failure { call() }
        reply(200, "<html>"); failure { call() }
        reply(200, """{"status":"failed"}"""); failure { call() }
        reply(400, """{"error":{"message":"API key not valid"}}"""); assertTrue("key" in failure { call() })
        // Exactly what the live service answered on 2026-12-23.
        reply(400, """[{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}]""")
        assertTrue("rejected the API key" in failure { call() })
        reply(429, "{}"); assertTrue("limit" in failure { call() })
        reply(404, "{}"); assertTrue("model" in failure { call() })
        assertTrue("Settings" in failure { call("") })
    }

    @Test fun `retries once when overloaded`() {
        reply(503, "{}"); reply(200, food(item()))
        assertEquals(1, call().items.size)
        assertEquals(2, server.requestCount)
    }
}

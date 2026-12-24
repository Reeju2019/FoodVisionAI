package com.reeju.foodvision.data

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import androidx.core.content.edit
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

class Settings(context: Context, file: String = "settings") {
    private val prefs = context.getSharedPreferences(file, Context.MODE_PRIVATE)

    var model: String
        get() = prefs.getString("model", null) ?: DEFAULT_MODEL
        set(v) = prefs.edit { putString("model", v.trim().ifEmpty { DEFAULT_MODEL }) }

    /** The phone's own model by default: no key, no internet. */
    var useCloud: Boolean
        get() = prefs.getBoolean("use_cloud", false)
        set(v) = prefs.edit { putBoolean("use_cloud", v) }

    /** Encrypted with a key that never leaves the phone's Keystore. Empty when unset or unreadable. */
    var apiKey: String
        get() = runCatching {
            val (iv, data) = prefs.getString("api_key", null)!!.split(':').map { Base64.decode(it, Base64.NO_WRAP) }
            cipher(Cipher.DECRYPT_MODE, iv).doFinal(data).decodeToString()
        }.getOrDefault("")
        set(v) = prefs.edit {
            if (v.isBlank()) remove("api_key") else {
                val c = cipher(Cipher.ENCRYPT_MODE, null)
                val data = c.doFinal(v.trim().encodeToByteArray())
                putString("api_key", listOf(c.iv, data).joinToString(":") { Base64.encodeToString(it, Base64.NO_WRAP) })
            }
        }

    private fun cipher(mode: Int, iv: ByteArray?) = Cipher.getInstance("AES/GCM/NoPadding").apply {
        if (iv == null) init(mode, secret()) else init(mode, secret(), GCMParameterSpec(128, iv))
    }

    private fun secret(): SecretKey {
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (store.getKey(ALIAS, null) as SecretKey?)?.let { return it }
        return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore").run {
            init(
                KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                    .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build(),
            )
            generateKey()
        }
    }

    companion object {
        const val DEFAULT_MODEL = "gemini-3.8-flash"
        private const val ALIAS = "foodvision_api_key"
    }
}

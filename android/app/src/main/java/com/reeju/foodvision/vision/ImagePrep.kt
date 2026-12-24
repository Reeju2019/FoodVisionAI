package com.reeju.foodvision.vision

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.time.Instant
import java.time.LocalDateTime
import java.time.ZoneId
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import kotlin.math.max
import kotlin.math.roundToInt

class PreparedImage(val jpeg: ByteArray, val takenAt: Instant?)

object ImagePrep {
    private const val MAX_EDGE = 1536

    /** Decodes any gallery format, applies rotation, shrinks it, and drops metadata such as location. */
    fun prepare(context: Context, uri: Uri): PreparedImage {
        val bitmap = try {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val scale = MAX_EDGE.toDouble() / max(info.size.width, info.size.height)
                if (scale < 1) decoder.setTargetSize(
                    (info.size.width * scale).roundToInt().coerceAtLeast(1),
                    (info.size.height * scale).roundToInt().coerceAtLeast(1),
                )
            }
        } catch (e: IOException) {
            throw VisionException("This photo could not be opened.", e)
        } catch (e: SecurityException) {
            throw VisionException("The app may no longer read this photo. Choose it again.", e)
        }
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, 88, out)
        bitmap.recycle()
        return PreparedImage(out.toByteArray(), takenAt(context, uri))
    }

    private fun takenAt(context: Context, uri: Uri): Instant? = runCatching {
        context.contentResolver.openInputStream(uri)?.use { stream ->
            val exif = ExifInterface(stream)
            val local = LocalDateTime.parse(
                exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)!!, DateTimeFormatter.ofPattern("yyyy:MM:dd HH:mm:ss"),
            )
            val offset = exif.getAttribute(ExifInterface.TAG_OFFSET_TIME_ORIGINAL)
            if (offset != null) local.toInstant(ZoneOffset.of(offset)) else local.atZone(ZoneId.systemDefault()).toInstant()
        }
    }.getOrNull()?.takeIf { it <= Instant.now() }
}

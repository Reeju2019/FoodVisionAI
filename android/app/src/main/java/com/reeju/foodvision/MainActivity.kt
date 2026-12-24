package com.reeju.foodvision

import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.core.content.IntentCompat
import com.reeju.foodvision.ui.*

/** The app is light in dark mode too, so the clock and icons stay dark. */
private val lightBars = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT)

class MainActivity : ComponentActivity() {
    private val model: AppViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(lightBars, lightBars)
        setContent { FoodVisionTheme { App(model) } }
        if (savedInstanceState == null) receive(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        receive(intent)
    }

    override fun onResume() {
        super.onResume()
        model.refreshHealth()
        model.checkPhoneAi()
    }

    private fun receive(intent: Intent) {
        if (intent.action != Intent.ACTION_SEND || intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0) return
        IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)?.let(model::analyse)
    }
}

/** Shown by Health Connect when the user asks why the app wants nutrition access. */
class PrivacyActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(lightBars, lightBars)
        setContent {
            FoodVisionTheme {
                Scaffold { pad ->
                    Column(Modifier.padding(pad).padding(24.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Text("How FoodVision uses your data", style = MaterialTheme.typography.headlineSmall)
                        Text(PRIVACY)
                    }
                }
            }
        }
    }
}

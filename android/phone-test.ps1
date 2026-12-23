# Pairs a phone over wireless debugging, installs FoodVision and opens it.
#   powershell -ExecutionPolicy Bypass -File android\phone-test.ps1
$ErrorActionPreference = 'Stop'
$adb = "$env:USERPROFILE\Android\Sdk\platform-tools\adb.exe"
$apk = "$PSScriptRoot\FoodVision.apk"
if (-not (Test-Path $apk)) { throw "Missing $apk. Build it first (see README)." }

function Get-Phone { & $adb devices | Select-String '^(\S+)\s+device$' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Where-Object { $_ -notlike 'emulator-*' } | Select-Object -First 1 }

$phone = Get-Phone
if (-not $phone) {
    Write-Host "On the phone: Settings > Developer options > Wireless debugging > Pair device with pairing code"
    & $adb pair (Read-Host 'IP address and port shown in that pairing window')
    Start-Sleep 3
    $phone = Get-Phone
    if (-not $phone) {
        & $adb connect (Read-Host 'IP address and port shown on the main Wireless debugging page')
        $phone = Get-Phone
    }
}
if (-not $phone) { throw 'Phone not connected.' }
Write-Host "Using $(& $adb -s $phone shell getprop ro.product.model)"
& $adb -s $phone install -r $apk
if ($LASTEXITCODE -ne 0) { throw 'Install failed.' }
& $adb -s $phone shell am start -n com.reeju.foodvision/.MainActivity | Out-Null
Write-Host @'

On the phone:
 1. FoodVision > Settings: paste your Gemini API key, Save settings
 2. Connect > allow Nutrition
 3. Samsung Health > Settings > Health Connect: allow reading Nutrition
 4. FoodVision > Choose photo, check the grams, Save meal
 5. Samsung Health > Food: is the meal there?
'@

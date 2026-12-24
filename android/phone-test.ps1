# Pairs a phone over wireless debugging, installs FoodVision and opens it.
#   powershell -ExecutionPolicy Bypass -File android\phone-test.ps1
$ErrorActionPreference = 'Stop'
$adb = "$env:USERPROFILE\Android\Sdk\platform-tools\adb.exe"
$apk = "$PSScriptRoot\FoodVision.apk"
if (-not (Test-Path $apk)) { throw "Missing $apk. Build it first (see README)." }

function Get-Phone { & $adb devices | Select-String '^(\S+)\s+device$' | ForEach-Object { $_.Matches[0].Groups[1].Value } | Where-Object { $_ -notlike 'emulator-*' } | Select-Object -First 1 }

function Find-Service($type) {
    & $adb mdns services | Select-String "$type\S*\s+(\d+\.\d+\.\d+\.\d+:\d+)" | ForEach-Object { $_.Matches[0].Groups[1].Value } | Select-Object -First 1
}

Clear-Host
& $adb start-server
$phone = Get-Phone
if (-not $phone) {
    Write-Host 'On the phone: Settings > Developer options > Wireless debugging > Pair device with pairing code'
    Write-Host 'Keep that window open. Waiting for it (up to 5 minutes)...'
    $pairing = $null
    for ($i = 0; $i -lt 150 -and -not $pairing; $i++) { $pairing = Find-Service '_adb-tls-pairing'; if (-not $pairing) { Start-Sleep 2 } }
    if (-not $pairing) { $pairing = Read-Host 'Not found automatically. Type the IP address and port shown in that window' }
    Write-Host "Found $pairing. Type the 6-digit code from the phone."
    & $adb pair $pairing
    if ($LASTEXITCODE -ne 0) { throw 'Pairing failed. Run this script again for a fresh code.' }
    for ($i = 0; $i -lt 10 -and -not $phone; $i++) {
        Start-Sleep 2
        $phone = Get-Phone
        if (-not $phone) { $address = Find-Service '_adb-tls-connect'; if ($address) { & $adb connect $address; $phone = Get-Phone } }
    }
}
if (-not $phone) { throw 'Phone not connected.' }
Write-Host "Using $(& $adb -s $phone shell getprop ro.product.model)"
& $adb -s $phone install -r $apk
if ($LASTEXITCODE -ne 0) { throw 'Install failed.' }
& $adb -s $phone shell am start -n com.reeju.foodvision/.MainActivity | Out-Null
Write-Host @'

On the phone:
 1. FoodVision uses the AI built into the phone. Phones without it: add foods by hand, or set up Google cloud in Settings
 2. Connect > allow Nutrition
 3. Samsung Health > Settings > Health Connect: allow reading Nutrition
 4. FoodVision > Choose photo, check the grams, Save meal
 5. Samsung Health > Food: is the meal there?
'@

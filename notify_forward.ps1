# フォワードテストの結果を画面右下に 5 秒だけ表示する (run_forward.bat から呼ばれる)
# Windows の通知機能 (トースト) は「応答不可」などの設定で黙って消されることがあるため使わず、
# 通知風の小さな窓を自前で表示する。窓はキーボード入力を奪わない (作業中でも邪魔にならない)。
# 実行には Windows PowerShell (powershell.exe) を使うこと。BOM 付き UTF-8 で保存すること。
param([int]$ExitCode = 0, [int]$Seconds = 5)

$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$jsonPath = Join-Path $dir "forward\notify.json"

if ($ExitCode -ne 0 -or -not (Test-Path $jsonPath)) {
    $title = "FX フォワードテスト"
    $line1 = "実行に失敗しました"
    $line2 = "forward\run.log を確認してください"
} else {
    $j = Get-Content $jsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $title = $j.title; $line1 = $j.line1; $line2 = $j.line2
}

# 高DPI対応: 表示スケールが 100% を超える画面でも、引き伸ばし (ぼやけ) なしで描画させる。
# 窓を作る前に宣言する必要がある。文字 (pt 指定) は自動で拡大率に合うので、
# ピクセルで指定する大きさ・位置だけ拡大率 $scale を掛ける。
Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices;
public static class DpiUtil {
    [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern IntPtr GetDC(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern int ReleaseDC(IntPtr hWnd, IntPtr hdc);
    [DllImport("gdi32.dll")] public static extern int GetDeviceCaps(IntPtr hdc, int index);
}
"@
try { $ok = [DpiUtil]::SetProcessDpiAwarenessContext([IntPtr]-4) } catch { $ok = $false }  # Per-Monitor V2
if (-not $ok) { [void][DpiUtil]::SetProcessDPIAware() }                                     # 古い Windows 向け
$hdc = [DpiUtil]::GetDC([IntPtr]::Zero)
$scale = [DpiUtil]::GetDeviceCaps($hdc, 88) / 96.0   # 88 = LOGPIXELSX (125% なら 1.25)
[void][DpiUtil]::ReleaseDC([IntPtr]::Zero, $hdc)
function S([double]$px) { [int][math]::Round($px * $scale) }

Add-Type -AssemblyName System.Windows.Forms, System.Drawing
# フォーカスを奪わず、最前面に出て、タスクバーにも出ない窓
Add-Type -WarningAction SilentlyContinue -ReferencedAssemblies System.Windows.Forms, System.Drawing -TypeDefinition @"
using System.Windows.Forms;
public class QuietPopup : Form {
    protected override bool ShowWithoutActivation { get { return true; } }
    protected override CreateParams CreateParams {
        get {
            CreateParams cp = base.CreateParams;
            cp.ExStyle |= 0x08000000 | 0x00000080 | 0x00000008; // NOACTIVATE | TOOLWINDOW | TOPMOST
            return cp;
        }
    }
}
"@

$form = New-Object QuietPopup
$form.FormBorderStyle = "None"
$form.ShowInTaskbar = $false
$form.TopMost = $true
$form.StartPosition = "Manual"
$form.Size = New-Object System.Drawing.Size((S 400), (S 104))
$form.BackColor = [System.Drawing.Color]::FromArgb(36, 36, 36)
$area = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea
$form.Location = New-Object System.Drawing.Point(($area.Right - $form.Width - (S 12)), ($area.Bottom - $form.Height - (S 12)))

# 左端の色帯 (損益がマイナスなら赤、それ以外は緑、失敗時は橙)
$bar = New-Object System.Windows.Forms.Panel
$bar.Dock = "Left"; $bar.Width = S 6
if ($ExitCode -ne 0) { $bar.BackColor = [System.Drawing.Color]::FromArgb(230, 140, 30) }
elseif ($line1 -match "-[0-9]") { $bar.BackColor = [System.Drawing.Color]::FromArgb(220, 70, 70) }
else { $bar.BackColor = [System.Drawing.Color]::FromArgb(60, 180, 100) }

$head = New-Object System.Windows.Forms.Label
$head.Text = $title
$head.ForeColor = [System.Drawing.Color]::White
$head.Font = New-Object System.Drawing.Font("Yu Gothic UI", 10, [System.Drawing.FontStyle]::Bold)
$head.Location = New-Object System.Drawing.Point((S 18), (S 12)); $head.AutoSize = $true

$body = New-Object System.Windows.Forms.Label
$body.Text = "$line1`n$line2"
$body.ForeColor = [System.Drawing.Color]::FromArgb(225, 225, 225)
$body.Font = New-Object System.Drawing.Font("Yu Gothic UI", 10)
$body.Location = New-Object System.Drawing.Point((S 18), (S 40)); $body.AutoSize = $true

$form.Controls.Add($head); $form.Controls.Add($body); $form.Controls.Add($bar)
# クリックしたらすぐ閉じる
foreach ($c in @($form, $head, $body)) { $c.Add_Click({ $form.Close() }) }

$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = $Seconds * 1000
$timer.Add_Tick({ $timer.Stop(); $form.Close() })
$timer.Start()
[System.Windows.Forms.Application]::Run($form)

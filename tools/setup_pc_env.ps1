# setup_pc_env.ps1 - run in an ELEVATED PowerShell (Run as administrator).
#
# Fixes the two environment gaps found on 2026-12-06:
#   1) Windows Firewall blocks the controller from connecting back to port 12225.
#   2) The wired NIC has no address on the field subnet (it sits on 169.254.x = no link/no DHCP).
#
# Address facts come from Code/robot/libiiwa/netcfg.py, and tests/test_netcfg.py fails
# if this script and the robot scripts disagree. Field subnet 192.168.1.0/24:
#   PC (listener)  192.168.1.182:12225   <- the cabinet dials in here
#   gripper        192.168.1.29:8888     <- address is known, so it doubles as the subnet probe
#   cabinet        192.168.1.100        <- read on smartPAD 2026-12-08 ("站点服务器 IP")
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File D:\iiwa-vision-grasp\tools\setup_pc_env.ps1
#
# Safe to run twice: every step checks before it changes anything.

$ErrorActionPreference = "Stop"

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host "NOT ELEVATED. Right-click PowerShell -> 'Run as administrator', then run again." -ForegroundColor Red
    exit 1
}

$want = "192.168.1.182"
$prefix = 24
$gripperHost = "192.168.1.29"
$gripperPort = 8888
$libiiwaPort = 12225
$cabinetHost = "192.168.1.100"

Write-Host "=== 1. firewall: allow inbound TCP $libiiwaPort ==="
$ruleName = "KUKA libiiwa 12225 TCP in"
if (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue) {
    Write-Host "  rule already exists, nothing to do"
} else {
    New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP `
        -LocalPort $libiiwaPort -Action Allow -Profile Any | Out-Null
    Write-Host "  created: $ruleName (inbound TCP $libiiwaPort, all profiles)"
}

Write-Host ""
Write-Host "=== 2. static IP on the wired NIC (field subnet 192.168.1.0/24) ==="
$nic = Get-NetAdapter -Physical | Where-Object {
    $_.InterfaceDescription -match "Realtek|Intel.*Ethernet|I21" -and $_.Name -notmatch "WLAN|Wi-Fi"
} | Select-Object -First 1

if (-not $nic) {
    Write-Host "  wired NIC not found - skipped. Set the IP by hand in ncpa.cpl." -ForegroundColor Yellow
    $target = $null
} else {
    $target = $nic.Name
    Write-Host "  adapter: $target  (status: $($nic.Status))"
    if ($nic.Status -ne "Up") {
        Write-Host "  NOTE: link is down. The address is still saved and applies when the cable is connected." -ForegroundColor Yellow
    }
    $current = Get-NetIPAddress -InterfaceAlias $target -AddressFamily IPv4 -ErrorAction SilentlyContinue
    if ($current -and ($current.IPAddress -contains $want)) {
        Write-Host "  already $want/$prefix, nothing to do"
    } else {
        if ($current) {
            $current | Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
            Write-Host "  removed old address(es): $($current.IPAddress -join ', ')"
        }
        New-NetIPAddress -InterfaceAlias $target -IPAddress $want -PrefixLength $prefix | Out-Null
        Write-Host "  set: $want/$prefix (no gateway - WLAN keeps the default route)"
    }
}

Write-Host ""
Write-Host "=== 3. verify ==="
Get-NetFirewallRule -DisplayName $ruleName | Select-Object DisplayName, Direction, Action, Enabled | Format-Table -AutoSize
if ($target) {
    Get-NetIPAddress -InterfaceAlias $target -AddressFamily IPv4 | Select-Object IPAddress, PrefixLength | Format-Table -AutoSize
}

# The gripper address is fixed and sits on the same switch as the cabinet, so a TCP
# connect to it proves NIC + cable + subnet without needing the cabinet address,
# which is documented nowhere in the package.
Write-Host "=== 4. subnet probe: gripper ${gripperHost}:${gripperPort} ==="
$probe = $null
try {
    $probe = Test-NetConnection -ComputerName $gripperHost -Port $gripperPort -WarningAction SilentlyContinue
} catch {
    Write-Host "  probe failed: $($_.Exception.Message)" -ForegroundColor Yellow
}
if ($probe -and $probe.TcpTestSucceeded) {
    Write-Host "  OK: gripper answered. Subnet is right, now check the cabinet below." -ForegroundColor Green
} else {
    Write-Host "  FAIL: no answer from the gripper. Check in this order:" -ForegroundColor Red
    Write-Host "    1) cable in, NIC status Up (else: plug it in and re-run)"
    Write-Host "    2) gripper powered (it answers on $gripperPort only when powered)"
    Write-Host "    3) this PC is on $want/$prefix - if not, re-run this script elevated"
}

Write-Host ""
Write-Host "=== 5. cabinet probe: $cabinetHost (ARP) ==="
# The cabinet is the side that dials in, so "PC is listening" is only half the story.
# ICMP is usually filtered by the controller; ARP is not. A real MAC here proves the
# cabinet sits on this wire - the last precondition before starting the smartPAD app.
$icmp = $null
try {
    $icmp = Test-NetConnection -ComputerName $cabinetHost -InformationLevel Quiet -WarningAction SilentlyContinue
} catch {
    $icmp = $false
}
$neighbor = Get-NetNeighbor -IPAddress $cabinetHost -ErrorAction SilentlyContinue |
    Where-Object { $_.LinkLayerAddress -and $_.LinkLayerAddress -ne "00-00-00-00-00-00" } |
    Select-Object -First 1
if ($neighbor) {
    Write-Host "  OK: $cabinetHost -> MAC $($neighbor.LinkLayerAddress) ($($neighbor.State))" -ForegroundColor Green
    if ($icmp) {
        Write-Host "  ICMP: reply"
    } else {
        Write-Host "  ICMP: no reply (normal - the controller filters ping; ARP is what counts)"
    }
} else {
    Write-Host "  no ARP entry for $cabinetHost. Check in this order:" -ForegroundColor Yellow
    Write-Host "    1) the address is still 192.168.1.100 (smartPAD: 站点 / 信息)"
    Write-Host "    2) this cable goes to the cabinet KLI port, not to a switch that only reaches the gripper"
    Write-Host "    3) the cabinet is powered"
}

Write-Host ""
Write-Host "Next: start the PC side FIRST, then start LibIiwa on smartPAD (reverse connection)."
Write-Host "  D:\iiwa-vision-grasp\.venv\Scripts\python.exe D:\iiwa-vision-grasp\Code\robot\libiiwa\read_iiwa.py"
Write-Host "  (defaults come from netcfg.py: $want port $libiiwaPort)"

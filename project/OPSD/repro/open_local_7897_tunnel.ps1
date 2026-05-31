param(
  [int]$LocalProxyPort = 7897,
  [int]$RemoteProxyPort = 17897,
  [string]$HostAlias = "zjgGroup-A800"
)

$ErrorActionPreference = "Stop"
Write-Host "Opening reverse tunnel: server 127.0.0.1:$RemoteProxyPort -> local 127.0.0.1:$LocalProxyPort"
Write-Host "Keep this window/session alive while downloading through the local VPN."
ssh -N -R "$RemoteProxyPort`:127.0.0.1:$LocalProxyPort" $HostAlias

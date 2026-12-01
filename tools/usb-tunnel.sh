#!/usr/bin/env bash
# Keep a USB-only link to the UNO Q alive (run from Git Bash on the Windows PC):
#   - adb forward  PC:2222 -> board:22         (SSH over the USB cable, no Wi-Fi)
#   - ssh -R 1080  board:1080 SOCKS5 -> PC     (board reaches the internet through the PC)
# On the board, jobs use: source ~/washer/proxy.env
ADB="/c/Users/$USERNAME/AppData/Local/Arduino15/packages/arduino/tools/adb/32.0.0/adb.exe"
while true; do
  "$ADB" forward tcp:2222 tcp:22 >/dev/null 2>&1
  ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
      -o ServerAliveCountMax=3 -R 127.0.0.1:1080 unoq-usb
  echo "$(date) tunnel dropped, reconnecting in 5s"
  sleep 5
done

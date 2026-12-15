#!/bin/sh
# SUDO_ASKPASS helper: shows a native macOS password dialog. Used only by pm-sudo.sh.
osascript -e 'text returned of (display dialog "llm-homelab (IDXl) pede sudo para rodar /usr/bin/powermetrics (só leitura de frequência/potência da GPU e temperatura). Digite sua senha para permitir." default answer "" with hidden answer with title "sudo: powermetrics" with icon caution buttons {"Cancelar", "Permitir"} default button "Permitir" cancel button "Cancelar")'

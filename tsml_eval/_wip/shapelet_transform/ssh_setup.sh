#!/usr/bin/env bash
# Give this machine password-free ssh to Iridis or hydra, as Tony's desktop has.
# Based on the desktop's ~/iridis.sh and ~/hydra.sh. Run in Git Bash on the
# Southampton network or VPN:
#
#   bash ssh_setup.sh iridis
#   bash ssh_setup.sh hydra
#
# It makes ~/.ssh/id_ed25519 if there is none (press Enter at the passphrase prompts
# for no passphrase), adds host entries to ~/.ssh/config, installs the public key
# (you type your password once) and tests a login without prompts. Rerunning it is
# safe: existing keys, entries and installed keys are left alone.
set -u
USER_NAME=ajb2u23
case "${1:-}" in
    iridis)
        # Iridis 6 and Iridis X share a home, so one install covers both.
        HOSTS="iridisx:loginx003.iridis.soton.ac.uk iridis6:login6001.iridis.soton.ac.uk"
        ;;
    hydra)
        HOSTS="hydra:uos-3lwrrh4.ecs.soton.ac.uk"
        ;;
    *)
        echo "Usage: bash ssh_setup.sh iridis|hydra"
        exit 1
        ;;
esac

mkdir -p ~/.ssh && chmod 700 ~/.ssh
if [ ! -f ~/.ssh/id_ed25519 ]; then
    echo "Creating ~/.ssh/id_ed25519. Press Enter at the passphrase prompts for no passphrase."
    ssh-keygen -t ed25519 -C "tony-$(hostname)" -f ~/.ssh/id_ed25519 || exit 1
fi

for pair in $HOSTS; do
    alias_name=${pair%%:*}
    host_name=${pair#*:}
    if ! grep -qE "^Host[[:space:]]+$alias_name[[:space:]]*$" ~/.ssh/config 2>/dev/null; then
        printf '\nHost %s\n    HostName %s\n    User %s\n' "$alias_name" "$host_name" "$USER_NAME" >> ~/.ssh/config
        echo "Added 'Host $alias_name' ($host_name) to ~/.ssh/config"
    else
        echo "Kept the existing 'Host $alias_name' entry in ~/.ssh/config (it needs User $USER_NAME)"
    fi
done

first=${HOSTS%% *}
first=${first%%:*}
ssh_opts=(-o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new)
if err=$(ssh -o BatchMode=yes "${ssh_opts[@]}" "$first" true 2>&1); then
    echo "The key already works on $first."
else
    case "$err" in
        *"resolve"*|*"timed out"*|*"unreachable"*)
            echo "Cannot reach $first: connect to the Southampton network or VPN, then rerun."
            echo "($err)"
            exit 1
            ;;
    esac
    echo "Installing the key on $first. Type your password when asked (nothing shows as you type)."
    ssh "${ssh_opts[@]}" "$first" \
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys" \
        < ~/.ssh/id_ed25519.pub || { echo "Could not install the key."; exit 1; }
fi

for pair in $HOSTS; do
    alias_name=${pair%%:*}
    printf '%s: ' "$alias_name"
    ssh -o BatchMode=yes "${ssh_opts[@]}" "$alias_name" hostname 2>&1 | tail -1
done

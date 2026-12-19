# Prompt for Codex: set up Iridis, hydra and the shared drive on this machine

Tony will ask you to read this file. Your job is to talk him through:
- password-free SSH from this machine to Iridis and to hydra (his office workstation);
- mapping his desktop's shared D drive;
- a few read-only checks afterwards.

Hali is out of scope: Claude runs Hali from Tony's desktop, and this machine stays off it.
After setup, read `CODEX_IRIDIS_HANDOVER.md` in this folder for the research work.

How to work with Tony:
- Do one step at a time. Say what the step does, give the exact command, and wait for him
  to confirm or paste the output before moving on.
- Run commands yourself when your sandbox allows it. Otherwise give them to Tony to type.
  Password prompts are always his to answer.
- Never ask for, type, store or echo a password or MFA code.
- Never print or copy the private key. The `.pub` file is safe to show.
- Downloads or installs on Iridis or hydra (pip, conda, curl) need Tony's permission each
  time. A `git pull` of his own repositories is fine. Never push from Iridis or hydra.
- No em dashes in anything you write.

## What the desktop does (the model to copy)

Tony's desktop uses OpenSSH from Git Bash with one ed25519 key without a passphrase, so
non-interactive commands (`ssh -o BatchMode=yes ...`) work without prompts. He installed
the key on each host with small Git Bash scripts (`~/iridis.sh`, `~/hydra.sh`).
`ssh_setup.sh` in this folder combines them for this machine.

| Host | Address | User | Network |
|---|---|---|---|
| Iridis X | `loginx003.iridis.soton.ac.uk` (alias `iridisx`) | `ajb2u23` | Southampton network or VPN |
| Iridis 6 | `login6001.iridis.soton.ac.uk` (alias `iridis6`) | `ajb2u23` | Southampton network or VPN |
| hydra | `uos-3lwrrh4.ecs.soton.ac.uk` (alias `hydra`) | `ajb2u23` | Southampton network or VPN |

- **Iridis home.** Iridis 6 and Iridis X share one home directory, so one key install
  covers both.
- **Cluster status.** Our notes record both Iridis clusters as shut down on 14 Dec 2026 (a
  365-day Slurm reservation). Tony says Iridis is usable again, so confirm which login
  nodes answer.
- **User name.** Always give it, as the script's `~/.ssh/config` entries do. Without it ssh
  sends the local Windows user name and hangs at a password prompt.

## Steps

1. **Network and tools.** Tony connects to the Southampton network or VPN and opens Git
   Bash (Git for Windows). Check with `ssh -V`. Windows' own OpenSSH in PowerShell reads
   the same `C:\Users\<user>\.ssh` files, so both shells work afterwards.

2. **Iridis.** From the repository root, on branch `ajb/stc`:
   ```bash
   bash tsml_eval/_wip/shapelet_transform/ssh_setup.sh iridis
   ```
   The script:
   - creates `~/.ssh/id_ed25519` if there is none. Tony presses Enter at the passphrase
     prompts, as on the desktop, so you can run commands without prompts. If he wants a
     passphrase, set up `ssh-agent` afterwards;
   - adds `iridisx` and `iridis6` entries to `~/.ssh/config`;
   - asks for his Iridis password once to install the key, accepting the host key on
     first contact;
   - prints the host name from each cluster.

   "Cannot reach" means the network step is missing. If the password login is refused,
   check the HPC Community wiki (SharePoint) or the "HPC Community" Teams group for the key
   or MFA policy.

3. **hydra.** Same again:
   ```bash
   bash tsml_eval/_wip/shapelet_transform/ssh_setup.sh hydra
   ```
   hydra is a separate machine, so it needs its own install and its own password prompt.

4. **Test without prompts.**
   ```bash
   ssh -o BatchMode=yes iridisx hostname
   ssh -o BatchMode=yes hydra hostname
   ```
   - "Permission denied (publickey)" means the key is not installed, or the permissions on
     `~/.ssh` or `authorized_keys` on the far side are wrong.
   - A hang means the user name is missing or the network is wrong.
   - If Iridis 6 does not answer, it may still be shut down; use Iridis X.

   Manual fallback, if the script cannot be used: create the key, add the host entries
   from the table above, then run, for each host:
   ```bash
   cat ~/.ssh/id_ed25519.pub | ssh <alias> 'mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys'
   ```

5. **Read-only checks on Iridis.** Run these and summarise them for Tony. Do not submit,
   start, stop or check any experiment yet.
   ```bash
   ssh -o BatchMode=yes iridisx 'bash -l -c "
   hostname; myquota 2>/dev/null | head -12
   sinfo -s 2>/dev/null | head -20
   squeue -u ajb2u23 -h -o \"%P %T\" | sort | uniq -c
   git -C ~/Code/tsml-eval branch --show-current; git -C ~/Code/tsml-eval log --oneline -1
   git -C ~/Code/aeon-head rev-parse HEAD 2>/dev/null
   ls ~/Code; ls ~/.conda/envs
   ~/.conda/envs/tsml-eval/bin/python -c \"import sys, sklearn, numpy, numba; print(sys.version.split()[0], sklearn.__version__, numpy.__version__, numba.__version__)\"
   ls ~/Data | head -30
   "'
   ```
   Report:
   - the scratch file quota (512,000 files soft; past the grace period every new file fails);
   - which partitions are up and the per-user limits (4 nodes per user before the shutdown);
   - any jobs of Tony's already queued: EEG and Universe work there is not yours, so leave
     it alone;
   - whether scikit-learn is 1.9.1 as on Hali (it was 1.8.0 on 15 Nov), which matters for
     reproducing STRIDE (see the handover);
   - whether `~/Code/aeon-head` is at `276368489`.

6. **Read-only checks on hydra.**
   ```bash
   ssh -o BatchMode=yes hydra 'hostname; uptime; df -h /home | tail -1; nvidia-smi -L; ls ~/Code; tmux ls 2>/dev/null'
   ```
   What to know about hydra:
   - 64 cores, 187 GB RAM and 4 RTX 2000 Ada GPUs (16 GB each);
   - `/home` is 80 GB and was 85% full, so keep big results off it;
   - there is no Slurm: experiments use the runner's TOMLs with `cluster = "hydra"` and
     `run_local.py` (see `UNIVERSE_HANDOVER.md` at the repository root);
   - a separate Claude agent on hydra works on forecasting. Leave its sessions and files
     alone;
   - run nothing on hydra until Tony says what it is for.

7. **Shared D drive.** Tony's desktop shares its D drive, read-only, as
   `\\DESKTOP-M03I6P3\D` (the character after M is the digit zero, the one after 3 is a
   capital I; case does not matter) or `\\192.168.0.39\D`.

   State on the desktop (checked by Claude, 19 Dec):
   - on the BT home network by Ethernet, address `192.168.0.39`;
   - network set to Private, so the firewall allows file sharing;
   - the share is up;
   - the desktop's VPN (UEA, for Hali) is split tunnel: only UEA addresses go through it,
     so home network traffic stays on the cable.

   This machine is also on Ethernet but uses a different VPN (Southampton, for Iridis).
   The open question is whether that VPN takes over home network traffic. Work through
   these in PowerShell with the VPN connected, one at a time:

   a. **Same network.**
      ```
      ipconfig
      ```
      The Ethernet adapter's IPv4 address must start with `192.168.0.`. If it does not,
      the machine is on another network (a guest network or a different router), and it
      cannot see the desktop.

   b. **Does the VPN take local traffic?**
      ```
      Find-NetRoute -RemoteIPAddress 192.168.0.39 | Select-Object -Last 1 InterfaceAlias
      Test-NetConnection 192.168.0.39 -Port 445
      ```
      - Ethernet and `TcpTestSucceeded : True`: the VPN is fine; go to c.
      - The VPN adapter (names like PANGP, GlobalProtect, VPN): the Southampton VPN
        tunnels everything. Disconnect it, repeat b, and map the drive while it is off.
        The mapped drive then works only while the VPN is off; reconnect for Iridis.
      - Ethernet but the test fails: repeat with the VPN disconnected. If it still fails
        with no VPN, Tony asks Claude on the desktop to check its side.

   c. **Map the drive.**
      ```
      net use Z: \\192.168.0.39\D /user:DESKTOP-M03I6P3\Tony /persistent:yes
      ```
      The password is the desktop's Windows password (a local account, not a Microsoft
      account; the PIN does not work). Tony types it. "System error 53" (network path
      not found) means b failed. "System error 5" or "86" means the user name or password
      is wrong. File Explorer's Map network drive does the same (tick "Connect using
      different credentials").

   d. **Check.**
      ```
      dir Z:\Results
      ```
      In Git Bash the same folder is `/z/Results`. Results pulled from Hali are under
      `Z:\Results` (for example `Z:\Results\Shapeleter\UCR`).

   e. **If the VPN must stay on.** If the Southampton VPN blocks the drive and Tony wants
      it connected all the time, suggest a folder synced by both machines (OneDrive)
      instead. Do not change VPN settings.

   For notes in both directions Tony may later share a writable folder, for example
   `D:\STC-sync` as `\\DESKTOP-M03I6P3\STC-sync`, mapped the same way.

## Communicating with Claude

The desktop and this machine stay separate. Keep a dated log in the writable shared folder,
`codex-notes.md`: what was set up, what you start on Iridis (experiment names, commits,
results folders), and results ready to copy. Claude writes `claude-notes.md` in the same
folder. Code still moves through GitHub, branch `ajb/stc`: pull it on this machine, and
tell Tony when you push so the desktop can pull.

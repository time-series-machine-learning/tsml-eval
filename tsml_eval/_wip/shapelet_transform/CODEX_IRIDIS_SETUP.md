# Prompt for Codex: set up Iridis access from this machine

Tony will ask you to read this file. Your job is to talk him through giving this machine
SSH access to Iridis, one step at a time, then run a few read-only checks. Hali is out of
scope: Claude runs Hali from Tony's desktop, and this machine stays off it. After setup,
read `CODEX_IRIDIS_HANDOVER.md` in this folder for the research work.

How to work with Tony:
- Do one step at a time. Say what the step does, give the exact command, and wait for him
  to confirm or paste the output before moving on.
- Run commands yourself when your sandbox allows it. Otherwise give them to Tony to type.
- Never ask for, type, store or echo his password or MFA codes. He types those himself.
- Never print or copy the private key. The `.pub` file is safe to show.
- Downloads or installs on Iridis (pip, conda, curl) need Tony's permission each time.
  A `git pull` of his own repositories is fine. Never push from Iridis.
- No em dashes in anything you write.

## What the desktop does (the model to copy)

Tony's desktop uses OpenSSH from Git Bash with one ed25519 key without a passphrase, so
non-interactive commands (`ssh -o BatchMode=yes ...`) work without prompts. The same key is
registered on Iridis and Hali. Iridis accepts connections only from the Southampton network
or VPN. The user name is `ajb2u23` and must always be given (directly or in
`~/.ssh/config`). Without it, ssh sends the local Windows user name and hangs at a password
prompt.

Login hosts:
- Iridis X: `loginx003.iridis.soton.ac.uk`.
- Iridis 6: `login6001.iridis.soton.ac.uk` (also `login6002`, `login6003`).

Iridis 6 and Iridis X share one home directory, so a key registered once works on both.
Our notes record both clusters as shut down on 14 Dec 2026 (a 365-day Slurm reservation).
Tony says Iridis is usable again, so confirm which login nodes answer.

## Steps

1. **Network.** Tony connects to the Southampton network or VPN. Check that the host
   resolves:
   ```bash
   nslookup loginx003.iridis.soton.ac.uk
   ```
   "Could not resolve hostname" later means this step is missing.

2. **Tools.** Use Git Bash (Git for Windows), as on the desktop. Check with `ssh -V`.
   Windows' own OpenSSH in PowerShell reads the same `C:\Users\<user>\.ssh` files, so both
   shells work once this is set up.

3. **Key.** If `~/.ssh/id_ed25519` already exists, ask Tony before touching it. Otherwise:
   ```bash
   ssh-keygen -t ed25519 -C "tony-<machine name>"
   ```
   He presses Enter at the passphrase prompt (no passphrase), as on the desktop, so you can
   run commands without prompts. If he prefers a passphrase, set up `ssh-agent` instead.

4. **Config.** Append to `~/.ssh/config`, creating it if needed:
   ```
   Host iridisx
       HostName loginx003.iridis.soton.ac.uk
       User ajb2u23
   Host iridis6
       HostName login6001.iridis.soton.ac.uk
       User ajb2u23
   ```

5. **Register the key.** Tony logs in once with his password (and any MFA prompt) and
   appends the public key:
   ```bash
   cat ~/.ssh/id_ed25519.pub | ssh iridisx 'mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys'
   ```
   He accepts the host key the first time ("yes"). If password login is refused, check the
   Iridis HPC wiki (HPC Community on SharePoint, or the "HPC Community" Teams group) for
   the key or MFA policy. Alternatively, Tony can bring the `.pub` line to his desktop, and
   Claude adds it to `authorized_keys` when the desktop can reach Iridis.

6. **Test without prompts.**
   ```bash
   ssh -o BatchMode=yes iridisx hostname
   ssh -o BatchMode=yes iridis6 hostname
   ```
   - "Permission denied (publickey)" means the key is not registered, or the permissions on
     `~/.ssh` or `authorized_keys` on Iridis are wrong.
   - A hang means the user name is missing or the network is wrong.
   - If Iridis 6 does not answer, it may still be shut down; use Iridis X.

7. **Read-only checks.** Run these and summarise them for Tony. Do not submit, start, stop or
   check any experiment yet.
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
   Points to report:
   - the scratch file quota (512,000 files soft; past the grace period every new file fails);
   - which partitions are up and the per-user limits (4 nodes per user before the shutdown);
   - any jobs of Tony's already queued: EEG and Universe work there is not yours, so leave
     it alone;
   - whether scikit-learn is 1.9.1 as on Hali (it was 1.8.0 on 15 Nov), which matters for
     reproducing STRIDE (see the handover);
   - whether `~/Code/aeon-head` is at `276368489`.

## Communicating with Claude

The desktop and this machine stay separate. Tony hopes to pass messages through a shared
disk. Ask him for the folder path, then keep a dated log there, for example
`codex-notes.md`: what was set up, what you start on Iridis (experiment names, commits,
results folders), and results ready to copy. Claude writes `claude-notes.md` in the same
folder. Code still moves through GitHub, branch `ajb/stc`: pull it on this machine, and
tell Tony when you push so the desktop can pull.

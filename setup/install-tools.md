# Install the Tools: mise, uv and just

Every Knowthora workshop uses the same three tools. Install them once and they work for all the workshops.

| Tool | What it does |
|---|---|
| **mise** | Installs the other tools and pins their versions for each project |
| **uv** | Creates the Python environment and installs the packages, very fast |
| **just** | Runs the project commands: `just data`, `just train`, `just app` |

**You do not need to install Python.** Each workshop project installs the Python version it needs.

It takes about **15 minutes**. Follow the section for your system, then do the final check.

- [macOS](#macos)
- [Linux](#linux)
- [Windows](#windows)
- [Final check (all systems)](#final-check-all-systems)
- [Plan B: install uv and just without mise](#plan-b-install-uv-and-just-without-mise)
- [Troubleshooting](#troubleshooting)

---

## macOS

Open the **Terminal** app.

### 1. Install git

```bash
xcode-select --install
```

If it says the tools are already installed, that's fine: move on.

### 2. Install mise

```bash
curl https://mise.run | sh
```

### 3. Activate mise in your shell

macOS uses zsh by default:

```bash
echo 'eval "$(~/.local/bin/mise activate zsh)"' >> "${ZDOTDIR:-$HOME}/.zshrc"
```

If you use bash instead:

```bash
echo 'eval "$(~/.local/bin/mise activate bash)"' >> ~/.bashrc
```

If you installed mise with Homebrew (`brew install mise`) instead of step 2, write `mise` in place of `~/.local/bin/mise` in the line above.

### 4. Install uv and just

**Close the terminal and open a new one**, then:

```bash
mise use -g uv just
```

Now go to the [final check](#final-check-all-systems).

---

## Linux

These commands are for Ubuntu and Debian. On other distributions, install `curl` and `git` with your package manager, then continue from step 2.

### 1. Install curl and git

```bash
sudo apt update && sudo apt install -y curl git
```

### 2. Install mise

```bash
curl https://mise.run | sh
```

### 3. Activate mise in your shell

For bash (the default on most distributions):

```bash
echo 'eval "$(~/.local/bin/mise activate bash)"' >> ~/.bashrc
```

For zsh:

```bash
echo 'eval "$(~/.local/bin/mise activate zsh)"' >> "${ZDOTDIR:-$HOME}/.zshrc"
```

### 4. Install uv and just

**Close the terminal and open a new one**, then:

```bash
mise use -g uv just
```

Now go to the [final check](#final-check-all-systems).

---

## Windows

You have two options:

- **Option A: native Windows** with PowerShell 7. Follow the steps below.
- **Option B: WSL** (Windows Subsystem for Linux). If you already use WSL, open your Ubuntu terminal and follow the [Linux](#linux) section instead.

### 1. Install PowerShell 7 and git

Open **PowerShell** (search for it in the Start menu) and run:

```powershell
winget install --id Microsoft.PowerShell --source winget
winget install --id Git.Git --source winget
```

Close the window. From now on, open **PowerShell 7**: search for "PowerShell 7" in the Start menu, or type `pwsh` in a terminal. Check the version:

```powershell
$PSVersionTable.PSVersion
```

The `Major` number must be **7**.

### 2. Install mise

In PowerShell 7:

```powershell
winget install jdx.mise
```

### 3. Activate mise in your shell

Allow your PowerShell profile to run (needed once per user):

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Create your profile file if it does not exist yet:

```powershell
if (!(Test-Path $PROFILE)) { New-Item -Path $PROFILE -ItemType File -Force }
```

Add the activation line to it:

```powershell
Add-Content $PROFILE '(&mise activate pwsh) | Out-String | Invoke-Expression'
```

### 4. Install uv and just

**Close PowerShell 7 and open a new one**, then:

```powershell
mise use -g uv just
```

Now go to the [final check](#final-check-all-systems).

---

## Final check (all systems)

In a **new** terminal, run:

```bash
git --version
mise --version
uv --version
just --version
```

Each command must print a version number. You can also run:

```bash
mise doctor
```

It reports any problem with your setup.

**All four print a version? You're ready.** 🎉

---

## Plan B: install uv and just without mise

Use this only if mise does not work on your machine. The workshop still runs: you just won't get the pinned tool versions automatically.

**macOS and Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install rust-just
```

**Windows (PowerShell 7):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
winget install --id Casey.Just --exact
```

Open a new terminal and run the [final check](#final-check-all-systems), skipping `mise --version`.

---

## Troubleshooting

**`command not found` / `is not recognized`**
Close the terminal and open a new one: the tools are only visible to terminals opened after the install. If it still fails, check that the activation line from step 3 is in your shell file (`~/.zshrc`, `~/.bashrc`, or `$PROFILE` on Windows).

**Windows: the profile does not load (a red error about scripts being disabled)**
Run the `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` line from Windows step 3 again, then open a new PowerShell 7 window.

**Windows: `winget` is not recognized**
Install or update **App Installer** from the Microsoft Store, then try again.

**Behind a company proxy or firewall**
The downloads may be blocked. Try from a home network, or ask your IT team.

**Still stuck?**
Post in the workshop group with:

1. your system (macOS / Linux / Windows, and the version),
2. the command you ran,
3. the full error message (copy and paste the text, not a photo).

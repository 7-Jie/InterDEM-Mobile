# Quick Push to GitHub

Follow these steps to push your InterDEM-Mobile changes to GitHub.

## Step 1: Install Git

Download and install from: https://git-scm.com/

**After installation, restart your terminal/PowerShell.**

## Step 2: Open PowerShell and Run Commands

Navigate to your project:
```powershell
cd C:\JQ\InterDEM\InterDEM-Mobile
```

Configure Git (first time only):
```powershell
git config --global user.name "Your GitHub Username"
git config --global user.email "your.email@github.com"
```

Check current remote:
```powershell
git remote -v
```

If no remote is set, add it:
```powershell
git remote add origin https://github.com/7-Jie/InterDEM-Mobile.git
```

## Step 3: Commit and Push

Stage all changes:
```powershell
git add .
```

Commit with a message:
```powershell
git commit -m "feat: remote compute with worker pool and health checks

- Implement worker thread pool for parallel DEM physics
- Add robust socket error handling for crash prevention
- Add periodic health check polling for remote CPU info
- Support live particle spawning during remote compute
- Update UI to display 'Remote CPUs: N' when connected
- Add comprehensive REMOTE_SETUP.md guide
- Improve connection stability and error recovery"
```

Push to main branch:
```powershell
git push -u origin main
```

(Subsequent pushes just use `git push`)

## Step 4: Verify on GitHub

Go to https://github.com/7-Jie/InterDEM-Mobile and verify your changes are there.

## Step 5: Enable GitHub Pages Deployment

### Option A: Quick (GitHub Actions Auto-Deploy)

The repo should already have the workflow set up. Just commit a file to `.github/workflows/deploy.yml` with:

```yaml
name: Deploy to GitHub Pages

on:
  push:
    branches: [main]
  workflow_dispatch:

jobs:
  build-and-deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-node@v3
        with:
          node-version: '20'
      - run: npm ci
      - run: npm run build
      - uses: peaceiris/actions-gh-pages@v3
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
          publish_dir: ./dist
```

Then:
```powershell
git add .github/workflows/deploy.yml
git commit -m "ci: add GitHub Pages deployment workflow"
git push
```

GitHub will automatically build and deploy on every push to main.

### Option B: Verify Deployment

1. Go to https://github.com/7-Jie/InterDEM-Mobile/settings/pages
2. Ensure **Source** is set to "Deploy from a branch" → `gh-pages` branch
3. Check https://github.com/7-Jie/InterDEM-Mobile/actions for build status
4. Your live app will be at: https://7-jie.github.io/InterDEM-Mobile/

## Troubleshooting

### Git command not found after installation
Restart PowerShell or your IDE to pick up the new PATH.

### "fatal: 'origin' does not appear to be a 'git' repository"
```powershell
git remote add origin https://github.com/7-Jie/InterDEM-Mobile.git
git branch -M main
```

### Authentication error
Use a Personal Access Token instead of password:
```powershell
git remote set-url origin https://<YOUR_PAT>@github.com/7-Jie/InterDEM-Mobile.git
```

Create a PAT at: https://github.com/settings/tokens

### Deployment not updating
1. Check Actions tab: https://github.com/7-Jie/InterDEM-Mobile/actions
2. Verify `gh-pages` branch exists and has latest content
3. Clear browser cache (Ctrl+Shift+Delete)
4. Check Settings → Pages → Source is `gh-pages`

---

**For detailed guides, see:**
- **[REMOTE_SETUP.md](./REMOTE_SETUP.md)** — Remote compute configuration
- **[DEPLOYMENT_GUIDE.md](./DEPLOYMENT_GUIDE.md)** — Full deployment walkthrough
- **[README.md](./README.md)** — Project overview

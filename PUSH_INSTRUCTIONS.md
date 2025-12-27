# Push to GitHub - Authentication Required

## Issue
Permission denied when pushing to: `orthonormalcontractors-a11y/trinity-framework`

## Solutions

### Option 1: Use SSH (Recommended)

1. **Check if you have SSH keys:**
   ```bash
   ls -la ~/.ssh/id_*.pub
   ```

2. **If no SSH key exists, create one:**
   ```bash
   ssh-keygen -t ed25519 -C "your_email@example.com"
   # Press Enter to accept default location
   # Optionally set a passphrase
   ```

3. **Add SSH key to GitHub:**
   ```bash
   # Copy your public key
   cat ~/.ssh/id_ed25519.pub
   # Or if using RSA:
   cat ~/.ssh/id_rsa.pub
   ```
   
   Then:
   - Go to GitHub → Settings → SSH and GPG keys
   - Click "New SSH key"
   - Paste your public key
   - Save

4. **Update remote to use SSH:**
   ```bash
   cd "/Users/amy/OTR DNA"
   git remote set-url origin git@github.com:orthonormalcontractors-a11y/trinity-framework.git
   git push -u origin main
   ```

### Option 2: Use Personal Access Token (HTTPS)

1. **Create a Personal Access Token:**
   - Go to GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
   - Click "Generate new token (classic)"
   - Name: "Trinity Framework Push"
   - Select scopes: `repo` (full control of private repositories)
   - Generate token
   - **Copy the token immediately** (you won't see it again!)

2. **Push using token:**
   ```bash
   cd "/Users/amy/OTR DNA"
   git push -u origin main
   # When prompted for password, paste your token instead
   ```

   Or set it in the URL:
   ```bash
   git remote set-url origin https://YOUR_TOKEN@github.com/orthonormalcontractors-a11y/trinity-framework.git
   git push -u origin main
   ```

### Option 3: Check Repository Permissions

If you're part of the `orthonormalcontractors-a11y` organization:
- Verify you have write access to the repository
- Go to the repository → Settings → Collaborators
- Ensure your GitHub account has write permissions

### Option 4: Fork and Push (Alternative)

If you don't have direct access:
1. Fork the repository to your personal account
2. Push to your fork
3. Create a pull request

## Current Remote Configuration

```bash
git remote -v
```

Should show:
```
origin  https://github.com/orthonormalcontractors-a11y/trinity-framework.git (fetch)
origin  https://github.com/orthonormalcontractors-a11y/trinity-framework.git (push)
```

## Verify Authentication

Test SSH connection:
```bash
ssh -T git@github.com
```

Should return: `Hi orthonormalcontractors-a11y! You've successfully authenticated...`

## Quick Fix Commands

**For SSH:**
```bash
cd "/Users/amy/OTR DNA"
git remote set-url origin git@github.com:orthonormalcontractors-a11y/trinity-framework.git
git push -u origin main
```

**For HTTPS with token:**
```bash
cd "/Users/amy/OTR DNA"
# Replace YOUR_TOKEN with your actual token
git remote set-url origin https://YOUR_TOKEN@github.com/orthonormalcontractors-a11y/trinity-framework.git
git push -u origin main
```


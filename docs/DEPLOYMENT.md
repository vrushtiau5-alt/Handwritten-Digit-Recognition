# Handwritten Digit Recognition System — Enterprise Deployment Guide

Version: 1.0.0  
Target OS: Windows Server / Ubuntu Linux / Docker Containers

---

## 📌 Overview

This deployment manual details how to deploy the **Handwritten Digit Recognition System** in production environments. The platform includes cross-platform WSGI servers (**Waitress** for Windows, **Gunicorn** for Linux), Docker containerization, reverse proxy setups (Nginx), security header policies, environment variable management, and automated backups.

---

## 🛠️ Environment Variables Configuration

Copy `.env.example` to `.env` in the project root directory:

```bash
cp .env.example .env
```

| Variable Name | Default Value | Description |
| :--- | :--- | :--- |
| `FLASK_ENV` | `production` | Active environment (`development`, `testing`, `production`). |
| `SECRET_KEY` | `random_string` | Cryptographic secret key for session cookies. |
| `HOST` | `0.0.0.0` | Server bind host address. |
| `PORT` | `5000` | Listening HTTP port. |
| `MAX_CONTENT_LENGTH` | `5242880` | Maximum upload file size in bytes (5 MB). |
| `LOG_LEVEL` | `INFO` | System logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `MODEL_PATH` | `models/digit_model.keras` | Serialized CNN Keras model path. |

---

## 💻 1. Windows Production Deployment (Waitress)

On Windows operating systems, the production server uses **Waitress**, a multi-threaded pure-Python WSGI server.

### Step 1: Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Launch Waitress Production Server
```powershell
python run.py
```

Waitress will start serving requests at `http://127.0.0.1:5000` with multi-threading enabled (`threads=8`).

---

## 🐧 2. Linux Production Deployment (Gunicorn + Nginx)

On Linux servers (Ubuntu/Debian), **Gunicorn** provides high-throughput pre-fork worker process management paired with **Nginx** as a reverse proxy.

### Step 1: Install System & Python Packages
```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip libgl1-mesa-glx libglib2.0-0 nginx
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Start Gunicorn via production launcher
```bash
python3 run.py
```

### Step 3: Configure Nginx Reverse Proxy
Create Nginx configuration `/etc/nginx/sites-available/digit_app`:

```nginx
server {
    listen 80;
    server_name yourdomain.com;

    client_max_body_size 5M;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location /static/ {
        alias /var/www/digit_app/static/;
        expires 30d;
        add_header Cache-Control "public, max-age=31536000";
    }
}
```

Enable site and restart Nginx:
```bash
sudo ln -s /etc/nginx/sites-available/digit_app /etc/nginx/sites-enabled/
sudo systemctl restart nginx
```

---

## 🐳 3. Containerized Docker Deployment

### Docker Build & Run (Single Container)
```bash
# Build Docker image
docker build -t handwritten-digit-recognition:latest .

# Run Docker container
docker run -d -p 5000:5000 --name digit_app \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/history:/app/history \
  -v $(pwd)/backups:/app/backups \
  handwritten-digit-recognition:latest
```

### Docker Compose Orchestration
```bash
# Start container stack in detached mode
docker compose up -d

# Check status
docker compose ps

# View real-time logs
docker compose logs -f
```

---

## 📦 4. Automated Backup System

Run the backup utility to compress history logs, state files, uploads, and configuration into `backups/`:

```bash
python backup.py
```

To schedule daily backups on Linux via `cron`:
```cron
0 2 * * * cd /var/www/digit_app && /var/www/digit_app/.venv/bin/python backup.py >> /var/log/digit_backup.log 2>&1
```

---

## 🛠️ Troubleshooting & Diagnostics

- **Health Check Status**: `GET http://localhost:5000/health`
- **Resource Monitoring Metrics**: `GET http://localhost:5000/metrics`
- **View Web Application Logs**: Inspect `results/logs/web.log` or `logs/app.log`.

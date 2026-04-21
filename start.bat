@echo off
echo Lancement du backend Flask...
start "Backend" cmd /k "python -m backend.app"

echo Lancement du frontend React...
start "Frontend" cmd /k "cd frontend && npm run dev"

echo.
echo Backend : http://localhost:5000
echo Frontend : http://localhost:5173

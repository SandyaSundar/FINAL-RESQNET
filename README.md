# RESQNET

Simulation-based disaster-response platform for coordinating a drone fleet (centralised, decentralised and hybrid modes), with Gemini-assisted image analysis to prioritise zones.

This is a prototype: drones and missions are simulated.

## Structure
- `backend/`: FastAPI, simulation, coordination and image analysis (setup in `backend/README.md`)
- `frontend/`: React interface

## Run
Backend: `cd backend`, `pip install -r requirements.txt`, set up `.env` from `.env.example`, then `python -m uvicorn app.main:app --reload`.
Set `GEMINI_API_KEY` for new image analysis.

Frontend: `cd frontend`, `npm install`, `npm run dev`.

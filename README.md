# RESQNET — Intelligent Disaster Response & Drone Coordination Platform

**A simulation-based disaster response platform that uses intelligent drone coordination, image analysis, and real-time monitoring to support disaster assessment and emergency response planning.**

RESQNET explores how multiple drones can coordinate during disaster-response operations, identify and prioritize affected areas, and adapt to operational failures through different coordination strategies.

The platform brings together a Python-based backend, a React frontend, disaster datasets, simulation algorithms, and AI-assisted image analysis in one integrated application.

> **Project status:** Working prototype. Drone operations and missions are simulated; this platform does not directly control physical drones or provide validated real-world emergency-response decisions.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Our Solution](#our-solution)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Environment Configuration](#environment-configuration)
- [Running the Application](#running-the-application)
- [Simulation Workflow](#simulation-workflow)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Deployment](#deployment)
- [Current Limitations](#current-limitations)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Natural disasters such as cyclones, earthquakes, and floods can create large, rapidly changing emergency zones. Assessing affected locations and coordinating response resources across these areas is challenging.

RESQNET provides a simulation environment for exploring intelligent, multi-agent drone coordination in such scenarios.

The platform combines:

- Disaster-specific datasets and scenario configurations.
- Multi-drone coordination and task allocation.
- Priority-based assessment of disaster-affected areas.
- Drone movement and pathfinding within a simulated environment.
- Failure scenarios and coordination strategies.
- AI-assisted analysis of disaster imagery.
- A frontend dashboard for interacting with and monitoring simulations.

The objective is to explore how coordinated autonomous agents can improve disaster-area assessment and operational decision-making.

## Problem Statement

Disaster-response operations face several challenges:

1. **Large affected areas:** Assessing extensive disaster zones manually can be time-consuming.
2. **Resource coordination:** Multiple drones or response units need to distribute tasks efficiently.
3. **Dynamic priorities:** Different locations may require different levels of attention.
4. **Operational failures:** Communication or agent failures can disrupt coordinated operations.
5. **Limited visibility:** Response teams need a centralized view of ongoing assessment activities.

## Our Solution

RESQNET models a multi-agent drone response system in which simulated drones coordinate to assess disaster-affected areas.

The platform supports different coordination approaches:

- **Centralized coordination:** A central coordination mechanism manages task allocation.
- **Decentralized coordination:** Agents operate through distributed decision-making.
- **Hybrid coordination:** Combines centralized planning with distributed operational behavior.

The backend manages simulation logic, coordination, analysis, and API communication. The frontend provides the interface for configuring and observing the system.

---

## Key Features

### 1. Disaster Scenario Simulation

- Supports cyclone, earthquake, and flood scenarios.
- Uses disaster-specific image datasets.
- Loads scenario configurations from JSON files.
- Simulates drone missions in a grid-based environment.

### 2. Multi-Agent Drone Coordination

- Supports multiple simulated drones.
- Provides centralized, decentralized, and hybrid coordination approaches.
- Assigns tasks based on priority and reachability.
- Supports tasks that require multiple drones.

### 3. Priority-Based Assessment

- Uses image-analysis and priority-prediction components to help identify areas requiring attention.
- Supports Gemini-assisted image analysis.
- Maintains analysis results for disaster batches.

### 4. Pathfinding and Movement

- Simulates drone movement through traversable grid cells.
- Considers blocked and restricted cells.
- Tracks visited cells and coverage.
- Resolves conflicting movement intentions to avoid overlapping drone positions.

### 5. Failure Scenario Handling

- Includes failure-scenario configuration.
- Models operational constraints and blocked tasks.
- Supports coordination behavior when tasks or routes become unavailable.

### 6. Interactive Frontend

- React-based application interface.
- Simulation and monitoring views.
- Map-based visualization support.
- Charts and data visualization for presenting simulation information.
- State management for frontend interactions.

### 7. Authentication

- Optional Google sign-in integration.
- Guest mode when Google authentication is not configured.
- Backend-side verification of Google ID tokens.
- HTTP-only session cookies.

---

## System Architecture

RESQNET follows a frontend-backend architecture.

```text
                  RESQNET PLATFORM
                         |
             +-----------+-----------+
             |                       |
        FRONTEND                  BACKEND
        React + Vite              FastAPI
             |                       |
      User Interface          API Endpoints
      Dashboard               Simulation Engine
      Visualization           Coordination Logic
      Map Interface           Priority Prediction
             |                Image Analysis
             |                Authentication
             |                       |
             +---------- API --------+
                         |
                CONFIGURATION & DATA
                         |
              +----------+----------+
              |          |          |
          Disaster    Drone      Failure
          Scenarios   Config     Scenarios
              |
        Disaster Datasets
              |
        Analysis Results
```

### Frontend

The frontend provides the user-facing application, communicates with the backend APIs, and displays simulation information.

### Backend

The backend is responsible for:

- API request handling.
- Simulation initialization and execution.
- Drone coordination and task assignment.
- Image analysis and priority prediction.
- Authentication and session management.
- Database connectivity and health checks.

### Configuration and Data

The application uses JSON configuration files, CSV manifests, disaster image datasets, and analysis result files.

---

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React 18, TypeScript |
| Frontend tooling | Vite |
| Styling | CSS |
| Routing | React Router |
| State management | Zustand |
| Charts | Recharts |
| Map visualization | MapLibre GL |
| Backend | Python, FastAPI |
| API server | Uvicorn |
| Database integration | PostgreSQL, SQLAlchemy |
| Database driver | Psycopg |
| AI image analysis | Google Gemini |
| Authentication | Google Identity Services, Google token verification |
| Testing | Pytest |
| Configuration | JSON, CSV, environment variables |
| Version control | Git and GitHub |

---

## Repository Structure

```text
FINAL-RESQNET/
│
├── backend/
│   ├── app/
│   │   ├── algorithms/
│   │   ├── coordination/
│   │   ├── ...
│   │   └── main.py
│   │
│   ├── tests/
│   ├── datasets/
│   │   ├── cyclone/
│   │   ├── earthquake/
│   │   └── flood/
│   │
│   ├── analysis_results/
│   ├── archive/
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   ├── package-lock.json
│   ├── .env.example
│   └── ...
│
├── disaster_scenarios.json
├── drone_config.json
├── failure_scenarios.json
├── data_manifest.csv
├── data_manifest_dictionary.csv
├── .gitignore
└── README.md
```

**Directory responsibilities**

- `backend/app/` — Backend application, APIs, algorithms, and coordination logic.
- `backend/tests/` — Backend automated tests.
- `backend/datasets/` — Disaster image datasets organized by scenario.
- `backend/analysis_results/` — Stored batch analysis result files.
- `backend/archive/` — Preserved legacy source material.
- `frontend/src/` — React application source code.
- `disaster_scenarios.json` — Disaster scenario definitions.
- `drone_config.json` — Drone simulation configuration.
- `failure_scenarios.json` — Failure scenario definitions.
- `data_manifest.csv` — Dataset manifest.
- `data_manifest_dictionary.csv` — Dataset manifest field descriptions.

---

## Getting Started

### Prerequisites

Install the following before setting up the project:

- Python 3.11 or a compatible supported Python version.
- Node.js 20 or later.
- npm.
- Git.
- PostgreSQL, if using a PostgreSQL-backed configuration.
- A Google Gemini API key, if running new Gemini-assisted image analysis.
- A Google OAuth Web Client ID, if enabling Google sign-in.

### 1. Clone the repository

```bash
git clone https://github.com/SandyaSundar/FINAL-RESQNET.git
cd FINAL-RESQNET
```

### 2. Set up the backend

Open a terminal at the repository root.

**Windows PowerShell:**

```powershell
cd backend

py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

Create the local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and configure the required values.

### 3. Set up the frontend

Open another terminal at the repository root:

```bash
cd frontend
npm install
```

Create the frontend environment file:

```bash
```

Copy the example configuration:

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env.local
```

**Linux/macOS:**

```bash
cp .env.example .env.local
```

---

## Environment Configuration

Environment files are used to keep local configuration and credentials outside the Git repository.

### Backend configuration

File: `backend/.env`

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | PostgreSQL database connection URL |
| `RESQNET_DEMO_MODE` | Enables demo database behavior |
| `CORS_ORIGINS` | Allowed frontend origins |
| `GOOGLE_CLIENT_ID` | Google OAuth Web Client ID |
| `AUTH_COOKIE_SECURE` | Controls secure session-cookie behavior |
| `AUTH_COOKIE_SAMESITE` | Controls cookie SameSite policy |
| `GEMINI_API_KEY` | Gemini API key |
| `GEMINI_MODEL` | Gemini model used for analysis |

For local development, configure the database URL with your own PostgreSQL credentials. URL-encode special characters in the database password.

If you do not want to configure a PostgreSQL database for a demo run, enable:

```env
RESQNET_DEMO_MODE=true
```

The demo mode provides a local SQLite database for the health-check functionality. It does not make simulation runs persistent.

For new Gemini-assisted image analysis, configure:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
```

### Frontend configuration

File: `frontend/.env.local`

| Variable | Purpose |
|---|---|
| `VITE_BACKEND_URL` | Backend API base URL |
| `VITE_MAP_LAT` | Map reference latitude |
| `VITE_MAP_LNG` | Map reference longitude |

For local development, leave `VITE_BACKEND_URL` blank to use the Vite same-origin `/api` proxy.

For deployment, configure it with the deployed backend URL as required by the frontend hosting setup.

**Security note:** Never commit `.env`, `.env.local`, API keys, database passwords, or other private credentials.

---

## Running the Application

Run the backend and frontend in separate terminals.

### Start the backend

From the `backend` directory, with the virtual environment activated:

```bash
python -m uvicorn app.main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

### Start the frontend

From the `frontend` directory:

```bash
npm run dev
```

Vite will display the local development URL in the terminal. The default development address is:

```text
http://localhost:5173
```

Open the frontend URL in your browser.

---

## Simulation Workflow

The basic simulation API workflow is:

1. Start the backend service.
2. Retrieve the available disaster scenarios.
3. Select a scenario.
4. Initialize a simulation run.
5. Advance the simulation through ticks.
6. Retrieve the updated simulation state.
7. Observe drone positions, task assignments, and coverage.

### Example API requests

Retrieve available scenarios:

```http
GET /api/simulations/scenarios
```

Create a simulation:

```http
POST /api/simulations
Content-Type: application/json

{
  "scenario_id": "earthquake"
}
```

Advance the simulation:

```http
POST /api/simulations/{run_id}/ticks
Content-Type: application/json

{
  "ticks": 10
}
```

Retrieve the simulation state:

```http
GET /api/simulations/{run_id}
```

The simulation uses deterministic, tick-based movement. Each tick advances an assigned drone by at most one traversable grid cell.

Simulation runs are held in backend process memory and are not persisted to PostgreSQL. Restarting the backend clears active runs.

---

## API Documentation

FastAPI provides interactive API documentation.

Once the backend is running, access:

| Resource | URL |
|---|---|
| API base | `http://127.0.0.1:8000` |
| Swagger UI | `http://127.0.0.1:8000/docs` |
| Health check | `http://127.0.0.1:8000/api/health` |

The backend also provides authentication and simulation endpoints.

For detailed implementation information, refer to [`backend/README.md`](backend/README.md).

---

## Testing

### Backend tests

From the `backend` directory:

```bash
python -m pytest -v
```

Latest integration validation:

- **201 tests passed.**
- 3 warnings were reported during that test run.

### Frontend production build

From the `frontend` directory:

```bash
npm run build
```

To preview the production build locally:

```bash
npm run preview
```

Latest integration validation:

- Production build completed successfully.
- npm dependency audit reported 0 vulnerabilities.

---

## Deployment

The project uses a separate frontend and backend deployment approach.

### Frontend

The React + Vite frontend can be deployed using a static hosting provider such as Vercel.

Configure the frontend environment variables in the hosting provider, especially the backend API URL.

### Backend

The FastAPI backend can be deployed using a Python application hosting provider such as Railway.

Configure:

- Backend build and start commands.
- Required environment variables.
- CORS origins.
- Database configuration, if required.
- Gemini API credentials, if using new image analysis.

For the Railway demo configuration, refer to the deployment instructions in [`backend/README.md`](backend/README.md).

**Deployment note:** Simulation runs currently use in-process memory. They can be lost when the backend restarts or is redeployed.

---

## Current Limitations

- Drone operations are simulated, not connected to physical drone hardware.
- Simulation runs are stored in process memory rather than persisted.
- Real-world drone communication, GPS navigation, and hardware failure behavior are outside the current prototype.
- AI-assisted image analysis depends on valid Gemini API configuration and service availability.
- The demo SQLite database is intended for health-check functionality, not persistent simulation storage.
- The simulation's collision and movement rules are grid-based and should not be interpreted as proof of real-world flight safety.

---

## Future Enhancements

Potential future development areas include:

- Integration with real drone telemetry and hardware.
- More advanced multi-agent coordination and optimization.
- Improved dynamic path planning.
- More comprehensive failure recovery strategies.
- Persistent simulation history and analytics.
- Expanded disaster datasets and model evaluation.
- Real-time communication between drone agents.
- More extensive testing of coordination strategies under complex scenarios.

---

## Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Run the relevant tests and production build.
5. Submit a pull request with a clear description of the changes.

---

## License

Add the applicable project license and attribution details here before distributing the project.

---

**RESQNET — Exploring intelligent multi-agent coordination for disaster response.**

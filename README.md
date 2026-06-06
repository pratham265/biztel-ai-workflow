# AI Workflow Automation Assignment

## Overview

This project automates extraction of operational data from uploaded machine shop documents using OCR and provides validation and dashboard analytics.

## Features

* File upload API
* OCR-based text extraction
* Record validation
* JSON export
* SQLite storage
* Dashboard analytics
* Frontend UI

## Architecture

Frontend (HTML/CSS/JS)
↓
FastAPI Backend
↓
OCR Processing
↓
Validation Engine
↓
SQLite Database
↓
Dashboard Analytics

## Setup

### Backend

cd backend

pip install -r requirements.txt

python3 -m uvicorn app:app --reload

### Frontend

cd frontend

python3 -m http.server 5500

Open:

http://localhost:5500

## API Endpoints

POST /upload

POST /extract

GET /records

GET /dashboard

## Assumptions

* Input documents are machine shop worksheets.
* OCR quality depends on image clarity.
* English language OCR is used.
* SQLite is sufficient for assignment-scale data.

## Tradeoffs

* SQLite chosen for simplicity.
* Basic validation rules implemented.
* Lightweight frontend without React framework.
* OCR accuracy prioritized over complex preprocessing.

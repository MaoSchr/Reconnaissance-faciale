This folder contains a minimal Angular front-end that calls the FastAPI backend at http://localhost:8000/analyze

Notes:
- This is a scaffold. The recommended way is to create a real Angular project with the Angular CLI:
  npm install -g @angular/cli
  ng new face-client
  Then replace the default AppComponent with the files in this folder.

Simpler alternative: use the provided `static.html` (in this folder) which performs the same POST request without using the Angular framework.

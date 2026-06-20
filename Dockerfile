# Use the official Python 3.14 slim image based on Debian Bookworm — minimizes attack surface by excluding compilers, headers, and build toolchains
FROM python:3.14-slim-bookworm

# Set the working directory inside the container to /app; all subsequent COPY, RUN, and CMD instructions resolve paths relative to this directory
WORKDIR /app

# Copy only the requirements file first — this exploits Docker's layer caching: dependency installation is only re-run when requirements.txt changes
COPY requirements.txt .

# Install Python packages system-wide via pip; --no-cache-dir prevents pip from storing downloaded wheels on the image layer, reducing image size
RUN pip install --no-cache-dir -r requirements.txt

# Copy the trained XGBoost model artifact into the container; this binary JSON file is read once at startup and held in process memory
COPY aml_model.json .

# Copy the FastAPI application source code into the container; this layer is invalidated on every code change, triggering a rebuild from this point onward
COPY api.py .

# Expose port 8000 to the container's network namespace — this is a documentation directive; actual port binding is controlled by the CMD instruction
EXPOSE 8000

# Define the container's entrypoint: launch Uvicorn as an ASGI server bound to all network interfaces (0.0.0.0) on port 8000
# --host 0.0.0.0 binds to every available NIC so the container is reachable from the Docker host and other containers on the same bridge network
# api:app references the FastAPI 'app' object inside the api.py module
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

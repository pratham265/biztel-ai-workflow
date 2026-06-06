const API_BASE = "http://127.0.0.1:8000";

async function loadDashboard() {
    try {
        const response = await fetch(`${API_BASE}/dashboard`);
        const data = await response.json();

        document.getElementById("uploads").innerText =
            data.total_uploads;

        document.getElementById("extractions").innerText =
            data.total_extractions;

        document.getElementById("failures").innerText =
            data.validation_failures;
    } catch (error) {
        console.error(error);
    }
}

async function uploadFile() {
    const fileInput = document.getElementById("fileInput");

    if (!fileInput.files.length) {
        alert("Select a file");
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    const response = await fetch(
        `${API_BASE}/extract`,
        {
            method: "POST",
            body: formData
        }
    );

    const data = await response.json();

    document.getElementById("result").textContent =
        JSON.stringify(data, null, 2);

    loadDashboard();
}

loadDashboard();
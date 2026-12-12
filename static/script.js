document.addEventListener("DOMContentLoaded", () => {
    const dropZone = document.getElementById("dropZone");
    const fileInput = document.getElementById("fileInput");
    const browseBtn = document.getElementById("browseBtn");
    const queuePanel = document.getElementById("queuePanel");
    const queueCountText = document.getElementById("queueCountText");
    const queueSizeText = document.getElementById("queueSizeText");
    const clearQueueBtn = document.getElementById("clearQueueBtn");
    const uploadBtn = document.getElementById("uploadBtn");
    const stagedFileList = document.getElementById("stagedFileList");
    const statusBanner = document.getElementById("statusBanner");

    const sceneFilter = document.getElementById("sceneFilter");
    const orientationFilter = document.getElementById("orientationFilter");
    const minScoreFilter = document.getElementById("minScoreFilter");
    const minScoreValue = document.getElementById("minScoreValue");
    const sharpOnlyFilter = document.getElementById("sharpOnlyFilter");
    const resetFiltersBtn = document.getElementById("resetFiltersBtn");

    // Person Face Search Elements
    const faceThresholdInput = document.getElementById("faceThresholdInput");
    const faceThresholdValue = document.getElementById("faceThresholdValue");
    const personSearchBtn = document.getElementById("personSearchBtn");
    const clearPersonFilterBtn = document.getElementById("clearPersonFilterBtn");
    const personFileInput = document.getElementById("personFileInput");

    const ingestedGrid = document.getElementById("ingestedGrid");
    const ingestedCount = document.getElementById("ingestedCount");
    const selectionSummary = document.getElementById("selectionSummary");
    const selectAllFilteredBtn = document.getElementById("selectAllFilteredBtn");
    const deselectAllBtn = document.getElementById("deselectAllBtn");
    const exportZipBtn = document.getElementById("exportZipBtn");
    const clearDbBtn = document.getElementById("clearDbBtn");

    const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"];

    let stagedFiles = [];
    let currentFilteredPhotos = [];
    let isPersonFilterActive = false;
    const selectedPhotoIds = new Set();

    function formatBytes(bytes) {
        if (bytes === 0) return "0 B";
        const k = 1024;
        const sizes = ["B", "KB", "MB", "GB"];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return `${(bytes / Math.pow(k, i)).toFixed(1)} ${sizes[i]}`;
    }

    function showStatus(message, type = "success") {
        statusBanner.textContent = message;
        statusBanner.className = `alert ${type}`;
        statusBanner.classList.remove("hidden");
    }

    function hideStatus() {
        statusBanner.classList.add("hidden");
    }

    function isValidImageFile(file) {
        const lowerName = file.name.toLowerCase();
        return ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    }

    function stageFiles(fileList) {
        hideStatus();
        let skipped = 0;

        Array.from(fileList).forEach((file) => {
            if (!isValidImageFile(file)) {
                skipped++;
                return;
            }
            const exists = stagedFiles.some((f) => f.name === file.name && f.size === file.size);
            if (!exists) {
                stagedFiles.push(file);
            }
        });

        if (skipped > 0) {
            showStatus(`Skipped ${skipped} unsupported file(s). Use JPG, PNG, WEBP, or BMP.`, "error");
        }
        renderStagedQueue();
    }

    function renderStagedQueue() {
        stagedFileList.innerHTML = "";
        if (stagedFiles.length === 0) {
            queuePanel.classList.add("hidden");
            return;
        }

        queuePanel.classList.remove("hidden");
        const totalBytes = stagedFiles.reduce((sum, f) => sum + f.size, 0);
        queueCountText.textContent = `${stagedFiles.length} file(s) selected`;
        queueSizeText.textContent = `(${formatBytes(totalBytes)})`;

        stagedFiles.forEach((file, idx) => {
            const li = document.createElement("li");
            li.className = "file-pill";
            li.innerHTML = `<span>${file.name} (${formatBytes(file.size)})</span>`;

            const removeBtn = document.createElement("button");
            removeBtn.type = "button";
            removeBtn.textContent = "x";
            removeBtn.addEventListener("click", () => {
                stagedFiles.splice(idx, 1);
                renderStagedQueue();
            });

            li.appendChild(removeBtn);
            stagedFileList.appendChild(li);
        });
    }

    function updateSelectionUI() {
        const count = selectedPhotoIds.size;
        selectionSummary.textContent = `${count} photo(s) selected for ZIP download`;
        exportZipBtn.textContent = `Download ZIP (${count})`;
        exportZipBtn.disabled = count === 0;
    }

    async function uploadStagedFiles() {
        if (stagedFiles.length === 0) return;

        const formData = new FormData();
        stagedFiles.forEach((file) => formData.append("files", file));

        uploadBtn.disabled = true;
        uploadBtn.textContent = "Analyzing Scenes & Faces...";
        hideStatus();

        try {
            const response = await fetch("/upload", { method: "POST", body: formData });
            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.detail?.message || result.detail || "Upload failed.");
            }

            if (Array.isArray(result.photos)) {
                result.photos.forEach((p) => {
                    if (p.is_sharp === 1) selectedPhotoIds.add(p.id);
                });
            }

            isPersonFilterActive = false;
            clearPersonFilterBtn.classList.add("hidden");
            showStatus(result.message, "success");
            stagedFiles = [];
            fileInput.value = "";
            renderStagedQueue();
            await fetchAndRenderPhotos();
        } catch (err) {
            showStatus(`Error: ${err.message}`, "error");
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.textContent = "Upload & Analyze";
        }
    }

    async function searchByPersonFace(file) {
        if (!file) return;

        const formData = new FormData();
        formData.append("reference_face", file);

        const threshold = (parseFloat(faceThresholdInput?.value || "68") / 100).toFixed(2);

        personSearchBtn.disabled = true;
        personSearchBtn.textContent = "Matching Face...";
        hideStatus();

        try {
            const response = await fetch(`/filter/person?threshold=${threshold}`, {
                method: "POST",
                body: formData
            });
            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Face search failed.");
            }

            isPersonFilterActive = true;
            clearPersonFilterBtn.classList.remove("hidden");
            currentFilteredPhotos = data.photos || [];
            ingestedCount.textContent = currentFilteredPhotos.length;
            renderGalleryCards(currentFilteredPhotos);
            updateSelectionUI();

            showStatus(
                `Found ${currentFilteredPhotos.length} photo(s) matching the selected person (Strictness: ${Math.round(threshold * 100)}%).`,
                "success"
            );
        } catch (err) {
            showStatus(`Face Search Error: ${err.message}`, "error");
        } finally {
            personSearchBtn.disabled = false;
            personSearchBtn.textContent = "Upload Person Photo";
            personFileInput.value = "";
        }
    }

    async function fetchAndRenderPhotos() {
        isPersonFilterActive = false;
        clearPersonFilterBtn.classList.add("hidden");

        const params = new URLSearchParams();
        if (sceneFilter.value !== "All") params.append("scene", sceneFilter.value);
        if (orientationFilter.value !== "All") params.append("orientation", orientationFilter.value);

        const minScore = parseFloat(minScoreFilter.value) || 0;
        if (minScore > 0) params.append("min_score", minScore.toString());

        try {
            const response = await fetch(`/photos?${params.toString()}`);
            if (!response.ok) throw new Error("Could not load photos.");
            const data = await response.json();

            let photos = data.photos || [];
            if (sharpOnlyFilter.checked) {
                photos = photos.filter((p) => Number(p.is_sharp) === 1);
            }

            currentFilteredPhotos = photos;
            ingestedCount.textContent = photos.length;
            renderGalleryCards(photos);
            updateSelectionUI();
        } catch (err) {
            showStatus(err.message, "error");
        }
    }

    function renderGalleryCards(photos) {
        ingestedGrid.innerHTML = "";

        if (photos.length === 0) {
            ingestedGrid.innerHTML = `<p class="empty-msg">No photos found matching the selected criteria.</p>`;
            return;
        }

        photos.forEach((photo) => {
            const isSharp = Number(photo.is_sharp) === 1;
            const isSelected = selectedPhotoIds.has(photo.id);
            const faceCount = Number(photo.face_count || 0);

            const card = document.createElement("div");
            card.className = `photo-card${isSelected ? " selected" : ""}`;

            const imgBox = document.createElement("div");
            imgBox.className = "img-box";

            const checkbox = document.createElement("input");
            checkbox.type = "checkbox";
            checkbox.className = "card-checkbox";
            checkbox.checked = isSelected;

            const toggleSelect = () => {
                if (selectedPhotoIds.has(photo.id)) {
                    selectedPhotoIds.delete(photo.id);
                    card.classList.remove("selected");
                    checkbox.checked = false;
                } else {
                    selectedPhotoIds.add(photo.id);
                    card.classList.add("selected");
                    checkbox.checked = true;
                }
                updateSelectionUI();
            };

            checkbox.addEventListener("click", (e) => {
                e.stopPropagation();
                toggleSelect();
            });
            imgBox.addEventListener("click", toggleSelect);

            const img = document.createElement("img");
            img.src = photo.thumb_url || photo.filepath;
            img.alt = photo.original_name;
            img.loading = "lazy";

            const badge = document.createElement("span");
            badge.className = `status-tag ${isSharp ? "tag-sharp" : "tag-blurry"}`;
            badge.textContent = isSharp ? "Sharp" : "Blurry";

            imgBox.appendChild(checkbox);
            imgBox.appendChild(img);
            imgBox.appendChild(badge);

            if (photo.match_score !== undefined) {
                const matchBadge = document.createElement("span");
                matchBadge.className = "match-tag";
                matchBadge.textContent = `Match: ${photo.match_score}%`;
                imgBox.appendChild(matchBadge);
            }

            const body = document.createElement("div");
            body.className = "card-body";
            body.innerHTML = `
                <div class="photo-title" title="${photo.original_name}">${photo.original_name}</div>
                <div class="tag-row">
                    <span class="info-badge">${photo.scene_tag || "General"}</span>
                    <span class="info-badge">${photo.orientation || "Landscape"}</span>
                    <span class="info-badge">${photo.exposure_status || "Pending"}</span>
                    <span class="info-badge">${faceCount} Face${faceCount === 1 ? "" : "s"}</span>
                </div>
                <div class="scores-line">
                    <span>Score: <strong>${Number(photo.overall_score || 0).toFixed(1)}</strong></span>
                    <span>Sharp: <strong>${Number(photo.sharpness_score || 0).toFixed(1)}</strong></span>
                    <span>Exp: <strong>${Number(photo.exposure_score || 0).toFixed(1)}</strong></span>
                </div>
                <a class="view-link" href="${photo.filepath}" target="_blank" rel="noopener">Open Full Image</a>
            `;

            card.appendChild(imgBox);
            card.appendChild(body);
            ingestedGrid.appendChild(card);
        });
    }

    async function downloadSelectedAsZip() {
        const ids = Array.from(selectedPhotoIds);
        if (ids.length === 0) return;

        exportZipBtn.disabled = true;
        exportZipBtn.textContent = "Creating ZIP...";
        hideStatus();

        try {
            const response = await fetch("/export", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ photo_ids: ids })
            });

            if (!response.ok) throw new Error("Failed to create ZIP file.");

            const blob = await response.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "snapsort_filtered_photos.zip";
            document.body.appendChild(a);
            a.click();
            a.remove();
            setTimeout(() => URL.revokeObjectURL(url), 5000);

            showStatus(`Downloaded ${ids.length} photo(s) in ZIP.`, "success");
        } catch (err) {
            showStatus(err.message, "error");
        } finally {
            updateSelectionUI();
        }
    }

    async function clearAllStorage() {
        if (!confirm("Delete all uploaded photos and clear database?")) return;
        try {
            const response = await fetch("/photos/clear", { method: "DELETE" });
            if (!response.ok) throw new Error("Failed to clear storage.");
            selectedPhotoIds.clear();
            showStatus("All photos cleared.", "success");
            await fetchAndRenderPhotos();
        } catch (err) {
            showStatus(err.message, "error");
        }
    }

    // Filter Event Listeners
    sceneFilter.addEventListener("change", fetchAndRenderPhotos);
    orientationFilter.addEventListener("change", fetchAndRenderPhotos);
    minScoreFilter.addEventListener("input", () => {
        minScoreValue.textContent = minScoreFilter.value;
    });
    minScoreFilter.addEventListener("change", fetchAndRenderPhotos);
    sharpOnlyFilter.addEventListener("change", fetchAndRenderPhotos);

    resetFiltersBtn.addEventListener("click", () => {
        sceneFilter.value = "All";
        orientationFilter.value = "All";
        minScoreFilter.value = "0";
        minScoreValue.textContent = "0";
        sharpOnlyFilter.checked = false;
        if (faceThresholdInput && faceThresholdValue) {
            faceThresholdInput.value = "68";
            faceThresholdValue.textContent = "68%";
        }
        hideStatus();
        fetchAndRenderPhotos();
    });

    // Person Face Search Listeners
    if (faceThresholdInput && faceThresholdValue) {
        faceThresholdInput.addEventListener("input", () => {
            faceThresholdValue.textContent = `${faceThresholdInput.value}%`;
        });
    }
    personSearchBtn.addEventListener("click", () => personFileInput.click());
    personFileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            searchByPersonFace(e.target.files[0]);
        }
    });
    clearPersonFilterBtn.addEventListener("click", () => {
        hideStatus();
        fetchAndRenderPhotos();
    });

    // Selection & Export Listeners
    selectAllFilteredBtn.addEventListener("click", () => {
        currentFilteredPhotos.forEach((p) => selectedPhotoIds.add(p.id));
        renderGalleryCards(currentFilteredPhotos);
        updateSelectionUI();
    });

    deselectAllBtn.addEventListener("click", () => {
        selectedPhotoIds.clear();
        renderGalleryCards(currentFilteredPhotos);
        updateSelectionUI();
    });

    exportZipBtn.addEventListener("click", downloadSelectedAsZip);
    clearDbBtn.addEventListener("click", clearAllStorage);

    // Upload Drag & Drop Listeners
    browseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });
    dropZone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) stageFiles(e.target.files);
    });

    ["dragenter", "dragover"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropZone.classList.add("drag-over");
        });
    });
    ["dragleave", "drop"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            dropZone.classList.remove("drag-over");
        });
    });
    dropZone.addEventListener("drop", (e) => {
        if (e.dataTransfer?.files?.length) stageFiles(e.dataTransfer.files);
    });

    clearQueueBtn.addEventListener("click", () => {
        stagedFiles = [];
        fileInput.value = "";
        renderStagedQueue();
    });
    uploadBtn.addEventListener("click", uploadStagedFiles);

    // Load Initial Gallery
    fetchAndRenderPhotos();
});
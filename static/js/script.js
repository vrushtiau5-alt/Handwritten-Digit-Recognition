/**
 * Handwritten Digit Recognition System - Client JavaScript Engine (Enterprise Edition)
 * Controls Dark Mode, Live Image Previews, HTML5 Draw Canvas Engine, Step Loading Animations,
 * Bootstrap Toast Notifications, and Canvas Base64 REST API Integration.
 */

document.addEventListener('DOMContentLoaded', () => {
    
    // -------------------------------------------------------------------------
    // 1. Dark Mode Controller (LocalStorage Persistence)
    // -------------------------------------------------------------------------
    const themeToggleBtn = document.getElementById('themeToggleBtn');
    const themeIcon = document.getElementById('themeIcon');
    const htmlElement = document.documentElement;

    function applyTheme(theme) {
        if (theme === 'dark') {
            htmlElement.setAttribute('data-bs-theme', 'dark');
            if (themeIcon) {
                themeIcon.classList.remove('fa-moon');
                themeIcon.classList.add('fa-sun');
            }
        } else {
            htmlElement.setAttribute('data-bs-theme', 'light');
            if (themeIcon) {
                themeIcon.classList.remove('fa-sun');
                themeIcon.classList.add('fa-moon');
            }
        }
        localStorage.setItem('theme', theme);
    }

    const savedTheme = localStorage.getItem('theme') || 'light';
    applyTheme(savedTheme);

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener('click', () => {
            const currentTheme = htmlElement.getAttribute('data-bs-theme') || 'light';
            const newTheme = currentTheme === 'light' ? 'dark' : 'light';
            applyTheme(newTheme);
        });
    }

    const currentYearEl = document.getElementById('currentYear');
    if (currentYearEl) {
        currentYearEl.textContent = new Date().getFullYear();
    }

    // -------------------------------------------------------------------------
    // 2. Toast Notification System
    // -------------------------------------------------------------------------
    function showToast(message, title = 'Notification', type = 'info') {
        const toastContainer = document.getElementById('toastContainer');
        if (!toastContainer) return;

        const toastId = 'toast-' + Date.now();
        let bgClass = 'bg-primary text-white';
        let iconClass = 'fa-circle-info';

        if (type === 'success') {
            bgClass = 'bg-success text-white';
            iconClass = 'fa-circle-check';
        } else if (type === 'warning') {
            bgClass = 'bg-warning text-dark';
            iconClass = 'fa-triangle-exclamation';
        } else if (type === 'danger') {
            bgClass = 'bg-danger text-white';
            iconClass = 'fa-circle-xmark';
        }

        const toastHTML = `
            <div id="${toastId}" class="toast align-items-center ${bgClass} border-0 shadow-lg mb-2" role="alert" aria-live="assertive" aria-atomic="true">
                <div class="d-flex">
                    <div class="toast-body d-flex align-items-center gap-2">
                        <i class="fa-solid ${iconClass} fs-5"></i>
                        <div>
                            <strong class="d-block me-auto">${title}</strong>
                            <span>${message}</span>
                        </div>
                    </div>
                    <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
                </div>
            </div>
        `;

        toastContainer.insertAdjacentHTML('beforeend', toastHTML);
        const toastEl = document.getElementById(toastId);
        const bsToast = new bootstrap.Toast(toastEl, { delay: 4000 });
        bsToast.show();

        toastEl.addEventListener('hidden.bs.toast', () => {
            toastEl.remove();
        });
    }

    if (document.getElementById('resultPageMarker')) {
        showToast('CNN Model successfully classified digit image.', '✓ Prediction Complete', 'success');
    }

    // -------------------------------------------------------------------------
    // 3. Live Image Preview & File Upload Handler
    // -------------------------------------------------------------------------
    const fileInput = document.getElementById('fileInput');
    const dropZone = document.getElementById('dropZone');
    const dropPrompt = document.getElementById('dropPrompt');
    const previewContainer = document.getElementById('previewContainer');
    const imagePreview = document.getElementById('imagePreview');
    const fileNameDisplay = document.getElementById('fileNameDisplay');
    const fileSizeDisplay = document.getElementById('fileSizeDisplay');
    const fileDimDisplay = document.getElementById('fileDimDisplay');
    const browseBtn = document.getElementById('browseBtn');
    const removeImageBtn = document.getElementById('removeImageBtn');
    const predictBtn = document.getElementById('predictBtn');
    const resetBtn = document.getElementById('resetBtn');
    const predictionForm = document.getElementById('predictionForm');
    const btnText = document.getElementById('btnText');
    const btnSpinner = document.getElementById('btnSpinner');
    const loadingStatusText = document.getElementById('loadingStatusText');
    const loadingProgressContainer = document.getElementById('loadingProgressContainer');

    function formatBytes(bytes, decimals = 1) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
    }

    function handleFileSelection(file) {
        if (!file) return;

        const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg'];
        if (!allowedTypes.includes(file.type)) {
            showToast('Unsupported format! Upload PNG, JPG, or JPEG images.', '⚠ Invalid File Format', 'warning');
            resetForm();
            return;
        }

        const maxSizeMB = 5;
        if (file.size > maxSizeMB * 1024 * 1024) {
            showToast(`File exceeds ${maxSizeMB}MB limit! Choose a smaller image.`, '⚠ Large File Size', 'warning');
            resetForm();
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            if (imagePreview) imagePreview.src = e.target.result;
            if (fileNameDisplay) fileNameDisplay.textContent = file.name;
            if (fileSizeDisplay) fileSizeDisplay.textContent = formatBytes(file.size);

            const imgObj = new Image();
            imgObj.onload = () => {
                if (fileDimDisplay) fileDimDisplay.textContent = `${imgObj.naturalWidth} × ${imgObj.naturalHeight} px`;
            };
            imgObj.src = e.target.result;

            if (dropPrompt) dropPrompt.classList.add('d-none');
            if (previewContainer) previewContainer.classList.remove('d-none');
            if (predictBtn) predictBtn.disabled = false;

            showToast(`Selected: ${file.name} (${formatBytes(file.size)})`, '✓ Image Selected', 'success');
        };
        reader.readAsDataURL(file);
    }

    function resetForm() {
        if (fileInput) fileInput.value = '';
        if (imagePreview) imagePreview.src = '#';
        if (fileNameDisplay) fileNameDisplay.textContent = '';
        if (fileSizeDisplay) fileSizeDisplay.textContent = '';
        if (fileDimDisplay) fileDimDisplay.textContent = '';

        if (previewContainer) previewContainer.classList.add('d-none');
        if (dropPrompt) dropPrompt.classList.remove('d-none');
        if (predictBtn) predictBtn.disabled = true;

        if (browseBtn) browseBtn.disabled = false;
        if (btnText && btnSpinner) {
            btnText.classList.remove('d-none');
            btnSpinner.classList.add('d-none');
        }
        if (loadingProgressContainer) {
            loadingProgressContainer.classList.add('d-none');
        }
    }

    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handleFileSelection(e.target.files[0]);
            }
        });
    }

    if (removeImageBtn) {
        removeImageBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            resetForm();
            showToast('Cleared image selection.', 'ℹ Form Reset', 'info');
        });
    }

    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            resetForm();
            showToast('Form cleared.', 'ℹ Reset Complete', 'info');
        });
    }

    if (dropZone) {
        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.remove('dragover');
            }, false);
        });

        dropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files && files[0]) {
                fileInput.files = files;
                handleFileSelection(files[0]);
            }
        }, false);
    }

    if (predictionForm) {
        predictionForm.addEventListener('submit', (e) => {
            if (!fileInput.files || !fileInput.files[0]) {
                e.preventDefault();
                showToast('Please select an image file first!', '⚠ No Image', 'warning');
                return;
            }

            predictBtn.disabled = true;
            if (browseBtn) browseBtn.disabled = true;
            if (resetBtn) resetBtn.disabled = true;

            btnText.classList.add('d-none');
            btnSpinner.classList.remove('d-none');

            if (loadingProgressContainer) {
                loadingProgressContainer.classList.remove('d-none');
            }

            const steps = [
                'Uploading image...',
                'Preprocessing pixel arrays...',
                'Running CNN model...',
                'Predicting digit class...'
            ];
            let stepIndex = 0;

            setInterval(() => {
                stepIndex = (stepIndex + 1) % steps.length;
                if (loadingStatusText) {
                    loadingStatusText.textContent = steps[stepIndex];
                }
            }, 350);
        });
    }

    // -------------------------------------------------------------------------
    // 4. HTML5 Interactive Drawing Canvas Engine
    // -------------------------------------------------------------------------
    const canvas = document.getElementById('digitCanvas');
    if (canvas) {
        const ctx = canvas.getContext('2d');
        const brushSlider = document.getElementById('brushSizeSlider');
        const brushVal = document.getElementById('brushSizeVal');
        const clearBtn = document.getElementById('clearCanvasBtn');
        const undoBtn = document.getElementById('undoCanvasBtn');
        const downloadBtn = document.getElementById('downloadCanvasBtn');
        const predictCanvasBtn = document.getElementById('predictCanvasBtn');
        const canvasBtnText = document.getElementById('canvasBtnText');
        const canvasBtnSpinner = document.getElementById('canvasBtnSpinner');

        let isDrawing = false;
        let strokeHistory = [];

        function initCanvas() {
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.strokeStyle = '#000000';
            ctx.lineWidth = brushSlider ? brushSlider.value : 15;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            saveStrokeState();
        }

        function saveStrokeState() {
            strokeHistory.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
            if (strokeHistory.length > 20) strokeHistory.shift();
        }

        initCanvas();

        if (brushSlider && brushVal) {
            brushSlider.addEventListener('input', (e) => {
                ctx.lineWidth = e.target.value;
                brushVal.textContent = `${e.target.value}px`;
            });
        }

        function getCanvasCoords(e) {
            const rect = canvas.getBoundingClientRect();
            const clientX = e.touches ? e.touches[0].clientX : e.clientX;
            const clientY = e.touches ? e.touches[0].clientY : e.clientY;
            return {
                x: (clientX - rect.left) * (canvas.width / rect.width),
                y: (clientY - rect.top) * (canvas.height / rect.height)
            };
        }

        function startDrawing(e) {
            e.preventDefault();
            isDrawing = true;
            const coords = getCanvasCoords(e);
            ctx.beginPath();
            ctx.moveTo(coords.x, coords.y);
        }

        function draw(e) {
            if (!isDrawing) return;
            e.preventDefault();
            const coords = getCanvasCoords(e);
            ctx.lineTo(coords.x, coords.y);
            ctx.stroke();
        }

        function stopDrawing(e) {
            if (isDrawing) {
                isDrawing = false;
                ctx.closePath();
                saveStrokeState();
            }
        }

        // Mouse Events
        canvas.addEventListener('mousedown', startDrawing);
        canvas.addEventListener('mousemove', draw);
        canvas.addEventListener('mouseup', stopDrawing);
        canvas.addEventListener('mouseleave', stopDrawing);

        // Touch Events for Mobile Devices
        canvas.addEventListener('touchstart', startDrawing, { passive: false });
        canvas.addEventListener('touchmove', draw, { passive: false });
        canvas.addEventListener('touchend', stopDrawing);

        if (clearBtn) {
            clearBtn.addEventListener('click', () => {
                initCanvas();
                strokeHistory = [];
                saveStrokeState();
                showToast('Canvas cleared.', 'ℹ Canvas Reset', 'info');
            });
        }

        if (undoBtn) {
            undoBtn.addEventListener('click', () => {
                if (strokeHistory.length > 1) {
                    strokeHistory.pop(); // Remove current state
                    const prevState = strokeHistory[strokeHistory.length - 1];
                    ctx.putImageData(prevState, 0, 0);
                    showToast('Undid last stroke.', 'ℹ Undo Stroke', 'info');
                } else {
                    showToast('Nothing to undo.', 'ℹ Undo Limit', 'warning');
                }
            });
        }

        if (downloadBtn) {
            downloadBtn.addEventListener('click', () => {
                const link = document.createElement('a');
                link.download = `digit_drawing_${Date.now()}.png`;
                link.href = canvas.toDataURL('image/png');
                link.click();
                showToast('Drawing PNG downloaded.', '✓ Download Complete', 'success');
            });
        }

        if (predictCanvasBtn) {
            predictCanvasBtn.addEventListener('click', async () => {
                const base64Data = canvas.toDataURL('image/png');

                predictCanvasBtn.disabled = true;
                if (canvasBtnText && canvasBtnSpinner) {
                    canvasBtnText.classList.add('d-none');
                    canvasBtnSpinner.classList.remove('d-none');
                }

                try {
                    const response = await fetch('/api/predict-canvas', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ image: base64Data })
                    });

                    const data = await response.json();

                    if (response.ok && data.prediction !== undefined) {
                        showToast(`Canvas Digit Predicted: Digit ${data.prediction} (${data.confidence}%)`, '✓ Prediction Success', 'success');
                        setTimeout(() => {
                            window.location.href = `/results/predictions/pred_${data.filename}`;
                        }, 1000);
                    } else {
                        showToast(data.error || 'Failed to predict canvas drawing.', '⚠ Prediction Failed', 'danger');
                    }
                } catch (err) {
                    showToast(`Error sending canvas prediction: ${err.message}`, '⚠ Connection Error', 'danger');
                } finally {
                    predictCanvasBtn.disabled = false;
                    if (canvasBtnText && canvasBtnSpinner) {
                        canvasBtnText.classList.remove('d-none');
                        canvasBtnSpinner.classList.add('d-none');
                    }
                }
            });
        }
    }

});

// Show the camera, freeze one frame and send it with the form
const form = document.getElementById('form');
const video = document.getElementById('video');
const start = document.getElementById('start');
const capture = document.getElementById('capture');
const statusLine = document.getElementById('status');
const fileInput = document.getElementById('photo');

start.addEventListener('click', async () => {
  try {
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 520 }, facingMode: 'environment' }
    });
    video.onloadeddata = () => { capture.disabled = false; };
    statusLine.textContent = 'Camera ready. Keep the whole abacus in view.';
  } catch (err) {
    statusLine.textContent = 'Camera not available. Upload a photograph instead.';
  }
});

capture.addEventListener('click', () => {
  if (!form.reportValidity()) return;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  capture.disabled = true;
  statusLine.textContent = 'Reading the abacus...';
  canvas.toBlob(blob => {
    const data = new DataTransfer();
    data.items.add(new File([blob], 'capture.jpg', { type: 'image/jpeg' }));
    fileInput.files = data.files;
    form.submit();
  }, 'image/jpeg', 0.92);
});

from threading import Thread
import platform
import cv2
import time


class ThreadedCamera(object):

    def __init__(self, src=0):

        # ✅ CAP_DSHOW is Windows-only; use CAP_ANY on other platforms
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY

        self.capture = cv2.VideoCapture(
            int(src) if str(src).isdigit() else src,
            backend
        )

        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        self.frame = None
        self.status = False

        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        while True:
            if self.capture.isOpened():
                self.status, self.frame = self.capture.read()
            time.sleep(0.01)

    def show_frame(self):
        return self.status, self.frame
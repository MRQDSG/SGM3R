"""One-way activation of sparse corrections to recurrent memory."""


class WritebackArming:
    def __init__(self, min_inliers, memory_mode):
        if type(min_inliers) is not int or min_inliers < 0:
            raise ValueError("writeback_arm_min_inliers must be a nonnegative integer")
        if min_inliers and memory_mode not in ("current", "damped100"):
            raise ValueError("writeback arming requires current or damped100")
        self.min_inliers = min_inliers
        self.armed = min_inliers == 0
        self.activation_frame = None

    def observe(self, frame, query):
        """Return True only on the frame that first activates writeback."""
        if self.armed or query is None or not query.success or query.num_inliers < self.min_inliers:
            return False
        self.armed = True
        self.activation_frame = frame
        return True

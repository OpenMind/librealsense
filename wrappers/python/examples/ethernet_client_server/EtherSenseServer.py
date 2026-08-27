import asyncore
import pickle
import socket
import struct
import sys

import cv2
import numpy as np
import pyrealsense2 as rs


mc_ip_address = "224.0.0.1"
port = 1024
chunk_size = 4096


def getDepthAndTimestamp(pipeline, depth_filter):
    """Capture a filtered depth frame and return it with its timestamp."""
    frames = pipeline.wait_for_frames()
    frames.keep()
    depth = frames.get_depth_frame()
    if depth:
        depth2 = depth_filter.process(depth)
        depth2.keep()
        depth_data = depth2.as_frame().get_data()
        depth_mat = np.asanyarray(depth_data)
        timestamp = frames.get_timestamp()
        return depth_mat, timestamp
    return None, None


def openPipeline():
    """Start the RealSense depth pipeline used by the Ethernet server."""
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipeline = rs.pipeline()
    pipeline.start(config)
    return pipeline


class DevNullHandler(asyncore.dispatcher_with_send):
    def handle_read(self):
        print(self.recv(1024))

    def handle_close(self):
        self.close()


class EtherSenseServer(asyncore.dispatcher):
    def __init__(self, address):
        super().__init__()
        print("Launching Realsense Camera Server")
        try:
            self.pipeline = openPipeline()
        except Exception:
            print("Unexpected error: ", sys.exc_info()[1])
            sys.exit(1)

        self.create_socket(socket.AF_INET, socket.SOCK_STREAM)
        print("sending acknowledgement to", address)

        self.decimate_filter = rs.decimation_filter()
        self.decimate_filter.set_option(rs.option.filter_magnitude, 2)
        self.frame_data = b""
        self.connect((address[0], 1024))
        self.packet_id = 0

    def handle_connect(self):
        print("connection received")

    def writable(self):
        return True

    def update_frame(self):
        depth, timestamp = getDepthAndTimestamp(
            self.pipeline,
            self.decimate_filter,
        )
        if depth is not None:
            data = pickle.dumps(depth)
            length = struct.pack("<I", len(data))
            timestamp_bytes = struct.pack("<d", timestamp)
            self.frame_data = length + timestamp_bytes + data

    def handle_write(self):
        if not hasattr(self, "frame_data"):
            self.update_frame()
        if len(self.frame_data) == 0:
            self.update_frame()
        else:
            remaining_size = self.send(self.frame_data)
            self.frame_data = self.frame_data[remaining_size:]

    def handle_close(self):
        self.close()


class MulticastServer(asyncore.dispatcher):
    def __init__(self, host=mc_ip_address, port=1024):
        super().__init__()
        server_address = ("", port)
        self.create_socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.bind(server_address)

    def handle_read(self):
        data, address = self.socket.recvfrom(42)
        print("Received multicast message %s bytes from %s" % (data, address))
        EtherSenseServer(address)
        print(data, file=sys.stderr)

    def writable(self):
        return False

    def handle_close(self):
        self.close()


def main(argv):
    """Start the multicast receiver and run the asyncore event loop."""
    MulticastServer()
    asyncore.loop()


if __name__ == "__main__":
    main(sys.argv[1:])

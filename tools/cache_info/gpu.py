"""Read CUDA device attributes without allocating model memory or running kernels."""
import ctypes as c
import json


def devices():
    driver = c.CDLL("libcuda.so.1")

    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver error {code}")

    check(driver.cuInit(0))
    count = c.c_int()
    check(driver.cuDeviceGetCount(c.byref(count)))
    for index in range(count.value):
        device = c.c_int()
        check(driver.cuDeviceGet(c.byref(device), index))
        name = c.create_string_buffer(256)
        check(driver.cuDeviceGetName(name, len(name), device))
        attrs = {}
        for label, attr in [('l2_bytes', 38), ('multiprocessors', 16),
                            ('shared_bytes_per_sm', 81), ('shared_bytes_per_block_optin', 97)]:
            v = c.c_int()
            check(driver.cuDeviceGetAttribute(c.byref(v), attr, device))
            attrs[label] = v.value
        yield dict(name=name.value.decode(), **attrs)


if __name__ == '__main__':
    print(json.dumps(list(devices()), indent=2))

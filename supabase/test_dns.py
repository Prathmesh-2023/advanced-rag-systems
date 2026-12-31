import socket

host = "db.oijwfxifgucjleqtfyih.supabase.co"

try:
    addresses = socket.getaddrinfo(host, 5432)
    for address in addresses:
        print(address)
except socket.gaierror as e:
    print("DNS failed:", e)

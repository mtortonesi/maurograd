require "socket"
require "tmpdir"
require "digest"
require "maurograd"

describe Maurograd::Datasets::Download do
  let(:download) { Maurograd::Datasets::Download }

  # A local web server with a file, a redirect to it, a redirect to itself
  # and one to another kind of address.
  def with_server
    server = TCPServer.new("127.0.0.1", 0)
    thread = Thread.new do
      loop do
        socket = server.accept
        path = socket.gets.to_s.split[1]
        nil until [nil, "\r\n"].include?(socket.gets)
        status, header, body =
          case path
          when "/file" then ["200 OK", nil, "contents"]
          when "/moved" then ["301 Moved Permanently", "Location: /file", "moved"]
          when "/loop" then ["302 Found", "Location: /loop", ""]
          when "/ftp" then ["302 Found", "Location: ftp://127.0.0.1/file", ""]
          else ["404 Not Found", nil, ""]
          end
        head = ["HTTP/1.1 #{status}", header, "Content-Length: #{body.bytesize}", "Connection: close"].compact
        socket.write(head.join("\r\n") + "\r\n\r\n" + body)
        socket.close
      end
    end
    Dir.mktmpdir { |dir| yield "http://127.0.0.1:#{server.addr[1]}", File.join(dir, "file") }
  ensure
    thread&.kill
    server&.close
  end

  it "follows redirects" do
    with_server do |url, path|
      download.fetch(dest_path: path, urls: ["#{url}/moved"], expected_md5: Digest::MD5.hexdigest("contents"))
      expect(File.read(path)).to be == "contents"
    end
  end

  it "tries the next URL after a failure" do
    with_server do |url, path|
      download.fetch(dest_path: path, urls: ["#{url}/missing", "#{url}/file"])
      expect(File.read(path)).to be == "contents"
    end
  end

  it "reports missing files, endless redirects, unsafe ones and wrong checksums" do
    with_server do |url, path|
      {"missing" => /HTTP 404/, "loop" => /too many redirects/, "ftp" => /unsafe redirect/, "file" => /MD5 mismatch/}.each do |name, message|
        expect { download.fetch(dest_path: path, urls: ["#{url}/#{name}"], expected_md5: "0") }.to raise_exception(RuntimeError, message: be =~ message)
        expect(Dir.children(File.dirname(path))).to be == []
      end
    end
  end
end

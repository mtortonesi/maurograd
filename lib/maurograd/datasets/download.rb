require "net/http"
require "uri"
require "fileutils"
require "digest"

module Maurograd
  module Datasets
    # Downloads the datasets' files.
    #
    # @api private
    module Download
      # Downloads a file, unless it's there already (with the right
      # checksum, if one is given).
      #
      # @param dest_path [String]
      # @param urls [Array<String>] tried in order
      # @param expected_md5 [String, nil]
      # @param force [Boolean] download even if the file exists
      # @param timeout [Numeric] seconds, to connect and for each read
      # @return [String] dest_path
      # @raise [RuntimeError] if every URL fails
      def self.fetch(dest_path:, urls:, expected_md5: nil,
        force: false, timeout: 30)
        # If it already exists and (if requested) the MD5 checks out, return right away.
        if !force && File.exist?(dest_path)
          if expected_md5
            got = Digest::MD5.file(dest_path).hexdigest
            return dest_path if got == expected_md5
            # MD5 mismatch: re-download below.
          else
            return dest_path
          end
        end

        FileUtils.mkdir_p(File.dirname(dest_path))
        tmp = dest_path + ".tmp"
        errors = []

        # Try each mirror/URL.
        Array(urls).each do |u|
          uri = u.is_a?(URI) ? u : URI.parse(u.to_s)
          begin
            File.open(tmp, "wb") do |f|
              Net::HTTP.start(
                uri.host,
                uri.port,
                use_ssl: uri.scheme == "https",
                open_timeout: timeout,
                read_timeout: timeout
              ) do |http|
                req = Net::HTTP::Get.new(uri)
                http.request(req) do |res|
                  unless res.is_a?(Net::HTTPSuccess)
                    raise "HTTP #{res.code} #{res.message} for #{uri}"
                  end
                  res.read_body { |chunk| f.write(chunk) }
                end
              end
            end

            if expected_md5
              got = Digest::MD5.file(tmp).hexdigest
              if got != expected_md5
                raise "MD5 mismatch for #{File.basename(dest_path)}: got #{got}, expected #{expected_md5}"
              end
            end

            FileUtils.mv(tmp, dest_path)
            return dest_path
          rescue => e
            errors << "#{uri} -> #{e.class}: #{e.message}"
            FileUtils.rm_f(tmp)
            next
          end
        end

        raise "All mirrors failed for #{dest_path}:\n" + errors.map { |x| "  - #{x}" }.join("\n")
      end
    end
  end
end

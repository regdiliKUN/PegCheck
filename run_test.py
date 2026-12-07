import sys, time
import pegcheck_core as c

if __name__ == "__main__":
    t = time.time(); s = c.Settings()
    parts = c.load_parts(sys.argv[1:] or ['samples/身体.stl', 'samples/头部.stl'], s)
    res = c.check_all(parts, s)
    for pr in res:
        print(pr.title, pr.axis.round(3), pr.reverse_min, len(pr.a_mesh.vertices))
        for row in c.rows_for(pr): print(row[1:])
    c.export_html(res, s, 'samples/report.html', parts)
    print('time', round(time.time() - t, 2))

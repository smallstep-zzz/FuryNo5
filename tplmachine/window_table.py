"""Gather static window coordinates across independent contiguous tensor rows."""

from .tcl_layout import emit_flat_gather


def emit_window_table(lines,*,offsets,rows,row_width,element):
    lines.extend([f'    offsets: [F]/i32 = vector([{", ".join(map(str,offsets))}])',
                  f'    row: [B]/i32 = arange(start=0, {rows})',
                  '    bases: [B]/i32 = tk.Elementwise(\n        %0 = read(row)\n'
                  f'        %1 = ve.exec(%0 *_i i{row_width})\n        write.to([B]/i32)\n    )',
                  '    safe: [F]/i32 = tk.Elementwise(\n        %0 = read(offsets)\n'
                  '        %1 = ve.exec(if %0 < i0 { i0 } else { %0 })\n        write.to([F]/i32)\n    )',
                  '    grid: [B,F]/i32 = tk.TensorOperation(\n        %0 = read(bases, broadcast_to=[B,F])\n'
                  '        write.to([B,F]/i32)\n    )',
                  '    absolute: [B,F]/i32 = tk.Elementwise(\n        %0 = read(grid)\n'
                  '        %1 = read(safe)\n        %2 = ve.exec(%0 +_fxp %1)\n        write.to([B,F]/i32)\n    )',
                  '    flattened: [N]/i32 = reshape(absolute)',
                  '    coords: [B,F]/i32 = tk.TensorOperation(\n        %0 = read(offsets, broadcast_to=[B,F])\n'
                  '        write.to([B,F]/i32)\n    )',
                  '    spatial_index: [R,T]/i32 = reshape(coords)'])
    return emit_flat_gather(lines,table='x',index='flattened',size_axis='S',count_axis='N',pad_axis='P',
                            first_axis='K',dtype=element,output_axes=['R','T'],prefix='window_')

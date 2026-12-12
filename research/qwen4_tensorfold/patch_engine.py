"""Patch the pinned recipe tree. Arm zero retains the native dispatch."""
from pathlib import Path
import sys

root=Path(sys.argv[1])/"zig/src/families/flashnext"
(root/"ablation.zig").write_text('''const std = @import("std");
const cuda = @import("cuda");
var initFn: *const fn() callconv(.c) void = undefined;
var modeFn: *const fn() callconv(.c) c_uint = undefined;
var projFn: *const fn(usize,usize,u64,u64,?*anyopaque) callconv(.c) c_int = undefined;
var headFn: *const fn(usize,u64,u64,?*anyopaque) callconv(.c) c_int = undefined;
pub fn init() !void {
    initFn = @ptrCast(@alignCast(std.c.dlsym(null,"q4init") orelse return error.MissingAblation));
    modeFn = @ptrCast(@alignCast(std.c.dlsym(null,"q4mode") orelse return error.MissingAblation));
    projFn = @ptrCast(@alignCast(std.c.dlsym(null,"q4project") orelse return error.MissingAblation));
    headFn = @ptrCast(@alignCast(std.c.dlsym(null,"q4head") orelse return error.MissingAblation));
    initFn();
}
pub fn mode() u64 { return modeFn(); }
pub fn proj(i:usize,n:usize,x:u64,y:u64,s:cuda.Stream) bool { return projFn(i,n,x,y,s.handle)!=0; }
pub fn head(n:usize,x:u64,y:u64,s:cuda.Stream) bool { return headFn(n,x,y,s.handle)!=0; }
''')
def edit(file,old,new):
    p=root/file;s=p.read_text();assert s.count(old)==1;p.write_text(s.replace(old,new))
edit("cuda_prompt.zig","if (!cuda.kernels.available) return error.BuiltWithoutKernels;\n        if ((world",
     'if (!cuda.kernels.available) return error.BuiltWithoutKernels;\n        try @import("ablation.zig").init();\n        if ((world')
edit("cuda_batch.zig","_ = try self.lane(s.mixed, s.xsm, lw.proj, s.proj, s.dummy, n, 1);",
     'if (self.hooks.prompt or !@import("ablation.zig").proj(layer,n,s.mixed,s.proj,self.stream)) { _ = try self.lane(s.mixed, s.xsm, lw.proj, s.proj, s.dummy, n, 1); }')
edit("cuda_batch_head.zig","|h2| try h2.project(self, self.m.head.native.?, out, n, self.hooks.head_k) else try self.projectHead(out, n);",
     '''|h2| {
                if (self.hooks.head_k != 1 or !@import("ablation.zig").head(n,s.mixed,out,self.stream)) {
                    try h2.project(self, self.m.head.native.?, out, n, self.hooks.head_k);
                }
            } else try self.projectHead(out, n);''')
p=root/"cuda_window_graph.zig"
s=p.read_text();assert s.count("var h: Hash = .{};")==5
p.write_text(s.replace("var h: Hash = .{};",'var h: Hash = .{};\n        h.fixed(@import("ablation.zig").mode());'))
